"""Test serialization to the Web Video Text Tracks (WebVTT) format.

The WebVTT data model itself (cue blocks, spans, timestamps) is tested in ``test_webvtt.py``.
"""

import logging
from pathlib import Path

import pytest

from docling_core.transforms.serializer.webvtt import WebVTTDocSerializer, WebVTTParams
from docling_core.types.doc import DocItemLabel, DoclingDocument, Formatting, TrackItem, TrackSource
from docling_core.types.doc.base import BoundingBox, Size
from docling_core.types.doc.document import ProvenanceItem
from docling_core.types.doc.webvtt import (
    WebVTTCueTextSpan,
    WebVTTCueVoiceSpan,
    WebVTTFile,
)
from tests.test_serialization import verify

# ===============================
# Examples of the WebVTT spec
# ===============================


@pytest.mark.parametrize(
    "example_num",
    [1, 2, 3, 4, 5],
)
def test_webvtt(example_num: int) -> None:
    src = Path(f"tests/data/doc/webvtt_example_{example_num:02d}.json")
    doc = DoclingDocument.load_from_json(src)

    ser = WebVTTDocSerializer(doc=doc)
    actual = ser.serialize().text
    verify(exp_file=src.with_suffix(".gt.vtt"), actual=actual)


# ===============================
# Parameters
# ===============================


def test_webvtt_params() -> None:
    """Test WebVTT serialization with WebVTTParams."""
    src = Path("./tests/data/doc/webvtt_example_01.json")
    doc = DoclingDocument.load_from_json(src)

    # Test with omit_hours_if_zero=True
    ser = WebVTTDocSerializer(doc=doc, params=WebVTTParams(omit_hours_if_zero=True))
    actual = ser.serialize().text
    assert "00:11.000 --> 00:13.000" in actual

    # Test with omit_voice_end=True
    ser = WebVTTDocSerializer(doc=doc, params=WebVTTParams(omit_voice_end=True))
    actual = ser.serialize().text
    assert "</v>" not in actual

    # Test with both parameters enabled
    ser = WebVTTDocSerializer(doc=doc, params=WebVTTParams(omit_hours_if_zero=True, omit_voice_end=True))
    actual = ser.serialize().text

    assert "00:11.000 --> 00:13.000" in actual
    assert "</v>" not in actual

    ser_default = WebVTTDocSerializer(doc=doc, params=WebVTTParams())
    actual_default = ser_default.serialize().text
    assert len(actual) <= len(actual_default) or actual != actual_default


def test_webvtt_serialize_param_patch_controls_formatting() -> None:
    """Per-call param patches reach WebVTT post_process: include_formatting is honored."""
    src = Path("./tests/data/doc/webvtt_example_02.json")
    doc = DoclingDocument.load_from_json(src)

    default = WebVTTDocSerializer(doc=doc).serialize().text
    assert "<i>" in default

    patched = WebVTTDocSerializer(doc=doc).serialize(include_formatting=False).text
    assert "<i>" not in patched
    # Voice spans are cue metadata, not formatting: they stay.
    assert "<v " in patched

    # The per-call patch matches the constructor-level parameter.
    ctor = WebVTTDocSerializer(doc=doc, params=WebVTTParams(include_formatting=False)).serialize().text
    assert patched == ctor

    # A per-call patch wins over the constructor parameter in both directions.
    restored = (
        WebVTTDocSerializer(doc=doc, params=WebVTTParams(include_formatting=False))
        .serialize(include_formatting=True)
        .text
    )
    assert restored == default


@pytest.mark.parametrize("voice", ["X", "", None])
@pytest.mark.parametrize("include_formatting", [True, False])
def test_webvtt_param_patch_preserves_document_voices(voice: str | None, include_formatting: bool) -> None:
    doc = DoclingDocument.load_from_json(Path("./tests/data/doc/webvtt_example_02.json"))
    expected = WebVTTDocSerializer(doc=doc).serialize(include_formatting=include_formatting).text
    actual = WebVTTDocSerializer(doc=doc).serialize(voice=voice, include_formatting=include_formatting).text
    assert "<v " in expected
    assert actual == expected


# ===============================
# Cue timings
# ===============================


def test_webvtt_instant_lasts_one_msec() -> None:
    """WebVTT needs a cue to end after it starts, so an instant gets a duration of 1 ms."""
    doc = DoclingDocument(name="doc")
    doc.add_text(label=DocItemLabel.TEXT, text="Hello", source=TrackSource(start_time=2, end_time=2))
    doc.add_text(label=DocItemLabel.TEXT, text="World", source=TrackSource(start_time=2, end_time=2))

    actual = WebVTTDocSerializer(doc=doc).serialize().text

    assert actual == "WEBVTT\n\n00:00:02.000 --> 00:00:02.001\nHello\nWorld"


def test_webvtt_cue_shorter_than_a_millisecond_stays_serializable(caplog: pytest.LogCaptureFixture) -> None:
    """A sub-millisecond track segment must not abort the whole serialization.

    TrackSource accepts any end_time greater than start_time, but WebVTT
    timestamps carry milliseconds only, so both ends used to round onto the
    same timestamp and WebVTTCueTimings rejected the zero-length cue. The cue is
    kept at the smallest representable span, and that loss of precision is
    reported in the logs instead of silently dropping the segment.
    """
    doc = DoclingDocument(name="sub-millisecond-cue")
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="short cue",
        source=TrackSource(start_time=11.00001, end_time=11.00002),
    )
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="normal cue",
        source=TrackSource(start_time=12.0, end_time=13.5),
    )

    with caplog.at_level(logging.WARNING, logger="docling_core.transforms.serializer.webvtt"):
        actual = WebVTTDocSerializer(doc=doc).serialize().text

    assert "00:00:11.000 --> 00:00:11.001" in actual
    assert "11.00001..11.00002" in caplog.text
    assert "short cue" in actual
    assert "00:00:12.000 --> 00:00:13.500" in actual
    assert "normal cue" in actual


# ===============================
# Cue text and voice
# ===============================


@pytest.mark.parametrize(
    ("text", "voice"),
    [
        ("Ask &copy and &amp; me", "Tom &amp; Jerry > Co"),
        ("x < y > z", "Tom &amp; Jerry > Co"),
        ("Tom & Jerry", None),
        ("Hello", "Tom & Jerry > Co"),
    ],
)
def test_webvtt_export_keeps_text_literal(text: str, voice: str | None) -> None:
    """Test that document text and voice names resembling markup or references are exported literally."""
    doc = DoclingDocument(name="refs")
    doc.add_text(
        label=DocItemLabel.TEXT,
        text=text,
        source=TrackSource(start_time=0.0, end_time=1.0, voice=voice),
    )

    vtt = WebVTTFile.parse(doc.export_to_vtt())

    assert len(vtt) == 1
    component = vtt.cue_blocks[0].payload[0].component
    if voice is not None:
        assert isinstance(component, WebVTTCueVoiceSpan)
        assert component.start_tag.annotation == voice
        component = component.internal_text.components[0].component
    assert isinstance(component, WebVTTCueTextSpan)
    assert component.text == text


def test_webvtt_export_keeps_stage_directions_outside_the_voice() -> None:
    """Adjacent italic runs need separate spans when only one has a speaker."""
    doc = DoclingDocument(name="captions")
    group = doc.add_inline_group()
    for text, voice in [("Run!", "Sam"), (" [door slams]", None)]:
        doc.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            parent=group,
            formatting=Formatting(italic=True),
            source=TrackSource(start_time=0, end_time=2, voice=voice),
        )

    assert doc.export_to_vtt().endswith("<v Sam><i>Run!</i></v><i> [door slams]</i>")


def test_webvtt_export_ends_bold_before_plain_text() -> None:
    """Starting italics inside a bold phrase must not extend the bold past the phrase."""
    doc = DoclingDocument(name="captions")
    group = doc.add_inline_group()
    for text, formatting in [
        ("Keep ", Formatting(bold=True)),
        ("quiet", Formatting(bold=True, italic=True)),
        (" please", None),
    ]:
        doc.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            parent=group,
            formatting=formatting,
            source=TrackSource(start_time=0, end_time=2),
        )

    assert doc.export_to_vtt().endswith("<b>Keep </b><i><b>quiet</b></i> please")


def test_webvtt_export_merges_bold_around_italic_run() -> None:
    """Keep the bold phrase together when only the middle run is italic."""
    doc = DoclingDocument(name="captions")
    group = doc.add_inline_group()
    for text, formatting in [
        ("A", Formatting(bold=True)),
        ("B", Formatting(bold=True, italic=True)),
        ("C", Formatting(bold=True)),
    ]:
        doc.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            parent=group,
            formatting=formatting,
            source=TrackSource(start_time=0, end_time=2),
        )

    assert doc.export_to_vtt().endswith("<b>A<i>B</i>C</b>")


# ===============================
# Cue order
# ===============================


def test_webvtt_export_fails_on_cues_out_of_order() -> None:
    """WebVTT cues must be in time order: reordering would not keep the document, so the export fails.

    The error names the cue and the two start times, but not the text of the document, which may not
    be read outside it. An untimed cue in between does not count: it is not in the WebVTT output.
    """
    doc = DoclingDocument(name="doc")
    doc.add_text(label=DocItemLabel.TEXT, text="Later", source=TrackSource(start_time=4, end_time=5))
    doc.add_text(label=DocItemLabel.TEXT, text="Untimed", source=_untimed())
    doc.add_text(label=DocItemLabel.TEXT, text="Earlier", source=TrackSource(start_time=3, end_time=4))

    with pytest.raises(ValueError) as exc_info:
        doc.export_to_vtt()

    message = str(exc_info.value)
    assert message == "Cannot export to WebVTT: cue 2 starts at 00:00:03.000, after cue 1 at 00:00:04.000"
    assert "Earlier" not in message


def test_webvtt_export_keeps_cues_with_the_same_start() -> None:
    """Cues may start at the same time: WebVTT only requires no earlier start."""
    doc = DoclingDocument(name="doc")
    doc.add_text(label=DocItemLabel.TEXT, text="One", source=TrackSource(start_time=4, end_time=5))
    doc.add_text(label=DocItemLabel.TEXT, text="Two", source=TrackSource(start_time=4, end_time=6))

    actual = doc.export_to_vtt()

    assert actual.index("One") < actual.index("Two")


# ===============================
# Cues that WebVTT cannot hold
# ===============================


def _untimed(voice: str | None = None) -> TrackSource:
    """A track cue without timing, as of a cue block that carries none."""
    return TrackSource(start_time=None, end_time=None, voice=voice)


def _formatted_turn(doc: DoclingDocument, track: TrackItem, *, start: float | None) -> TrackItem:
    """Add a formatted turn to a track: a cue with empty text and an inline group of runs."""
    source = _untimed("user") if start is None else TrackSource(start_time=start, end_time=start + 1, voice="user")
    turn = doc.add_text(label=DocItemLabel.TEXT, text="", parent=track, source=source)
    runs = doc.add_inline_group(parent=turn)
    doc.add_text(label=DocItemLabel.TEXT, text="formatted cue", parent=runs)
    return turn


def test_webvtt_export_skips_untimed_cues_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    """WebVTT needs times: cues without timing are left out, with a warning."""
    doc = DoclingDocument(name="doc")
    doc.add_text(label=DocItemLabel.TEXT, text="First", source=TrackSource(start_time=4, end_time=5))
    doc.add_text(label=DocItemLabel.TEXT, text="Untimed", source=_untimed("Ann"))
    doc.add_text(label=DocItemLabel.TEXT, text="Second", source=TrackSource(start_time=6, end_time=7, voice="Bob"))

    actual = doc.export_to_vtt()

    assert "Untimed" not in actual
    assert actual.index("First") < actual.index("Second")
    assert "1 track cue(s) without timing are not exported to WebVTT" in caplog.text


def test_webvtt_export_reports_untimed_formatted_turns(caplog: pytest.LogCaptureFixture) -> None:
    """A formatted turn without timing is left out like any other untimed cue, and is reported."""
    doc = DoclingDocument(name="doc")
    _formatted_turn(doc, doc.add_track(), start=None)

    actual = doc.export_to_vtt()

    assert "formatted cue" not in actual
    assert "1 track cue(s) without timing are not exported to WebVTT" in caplog.text


def test_webvtt_export_reports_only_cues_that_hold_text(caplog: pytest.LogCaptureFixture) -> None:
    """Only cues with text are reported: a cue with timing, or without text, loses nothing in WebVTT."""
    doc = DoclingDocument(name="doc")
    track = doc.add_track()
    doc.add_text(label=DocItemLabel.TEXT, text="", parent=track, source=_untimed())
    doc.add_text(label=DocItemLabel.TEXT, text="", parent=track, source=TrackSource(start_time=1, end_time=2))
    formatted = doc.add_text(label=DocItemLabel.TEXT, text="", parent=track, source=_untimed())
    doc.add_inline_group(parent=formatted)

    doc.export_to_vtt()

    assert "without timing" not in caplog.text


def test_webvtt_export_reports_only_cues_of_the_exported_pages(caplog: pytest.LogCaptureFixture) -> None:
    """The cues reported are the ones the export passes over: those on other pages are not named."""
    doc = DoclingDocument(name="doc")
    doc.add_page(page_no=1, size=Size(width=100, height=100))
    doc.add_page(page_no=2, size=Size(width=100, height=100))
    track = doc.add_track(prov=ProvenanceItem(page_no=1, bbox=BoundingBox(l=0, t=0, r=10, b=10), charspan=(0, 0)))
    doc.add_text(label=DocItemLabel.TEXT, text="on the page of its track", parent=track, source=_untimed())
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="on page two",
        parent=track,
        source=_untimed(),
        prov=ProvenanceItem(page_no=2, bbox=BoundingBox(l=0, t=0, r=10, b=10), charspan=(0, 0)),
    )

    WebVTTDocSerializer(doc=doc, params=WebVTTParams(pages={1})).serialize()

    assert "1 track cue(s) without timing are not exported to WebVTT" in caplog.text

    caplog.clear()
    WebVTTDocSerializer(doc=doc, params=WebVTTParams()).serialize()

    assert "2 track cue(s) without timing are not exported to WebVTT" in caplog.text


def test_webvtt_export_counts_the_cues_of_its_own_pass(caplog: pytest.LogCaptureFixture) -> None:
    """A pass reports the cues it leaves out: a pass over a single item does not add to a later one."""
    doc = DoclingDocument(name="doc")
    track = doc.add_track()
    doc.add_text(label=DocItemLabel.TEXT, text="untimed", parent=track, source=_untimed())

    serializer = WebVTTDocSerializer(doc=doc)
    serializer.serialize(item=track)  # a pass over the track alone
    serializer.serialize()  # the whole document

    assert "2 track cue(s)" not in caplog.text
    assert caplog.text.count("1 track cue(s) without timing are not exported to WebVTT") == 1
