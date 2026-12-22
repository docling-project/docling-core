import json
from pathlib import Path

import pytest
from PIL import Image as PILImage

from docling_core.types.doc import DocItemLabel, DoclingDocument
from docling_core.types.doc.document import DocTagsDocument

from .test_data_gen_flag import GEN_TEST_DATA


def verify(exp_file: Path, actual: dict):
    if GEN_TEST_DATA:
        with open(exp_file, "w", encoding="utf-8") as f:
            json.dump(actual, f, indent=2)
            f.write("\n")
    else:
        with open(exp_file, encoding="utf-8") as f:
            expected = json.load(f)

        # we removed image URIs in both dicts for lossy comparison
        # as the test was flaky due to URIs
        def strip_image_uris(d):
            if isinstance(d, dict):
                return {k: strip_image_uris(v) for k, v in d.items() if k not in {"uri", "image_uri"}}
            elif isinstance(d, list):
                return [strip_image_uris(x) for x in d]
            else:
                return d

        expected_stripped = strip_image_uris(expected)
        actual_stripped = strip_image_uris(actual)
        assert expected_stripped == actual_stripped, "Dicts differ (ignoring image URIs)"

        if "data:image/png;base64" in str(expected):
            # check if the image URIs are the same
            assert "data:image/png;base64" in str(actual), "Image URIs does not exist"


def test_doctags_load_from_files():
    doctags_doc = DocTagsDocument.from_doctags_and_image_pairs(
        [Path("tests/data/doc/page_with_pic.dt")],
        [Path("tests/data/doc/page_with_pic.png")],
    )

    doc = DoclingDocument.load_from_doctags(doctags_doc)
    exp = "tests/data/doc/page_with_pic_from_files.dt.json"
    verify(
        exp_file=exp,
        actual=doc.export_to_dict(),
    )


def test_doctags_load_from_memory():
    with Path("tests/data/doc/page_with_pic.dt").open() as file:
        doctags = file.read()
    image = PILImage.open(Path("tests/data/doc/page_with_pic.png"))

    doctags_doc = DocTagsDocument.from_doctags_and_image_pairs([doctags], [image])

    doc = DoclingDocument.load_from_doctags(doctags_doc)

    exp = "tests/data/doc/page_with_pic.dt.json"
    verify(
        exp_file=exp,
        actual=doc.export_to_dict(),
    )


def test_doctags_load_without_image():
    with Path("tests/data/doc/page_with_pic.dt").open() as file:
        doctags = file.read()
    doctags_doc = DocTagsDocument.from_doctags_and_image_pairs([doctags], None)
    doc = DoclingDocument.load_from_doctags(doctags_doc)
    exp = "tests/data/doc/page_without_pic.dt.json"
    verify(
        exp_file=exp,
        actual=doc.export_to_dict(),
    )


def test_doctags_load_for_kv_region():
    with Path("tests/data/doc/doc_with_kv.dt").open() as file:
        doctags = file.read()
    image = PILImage.open(Path("tests/data/doc/doc_with_kv.png"))
    doctags_doc = DocTagsDocument.from_doctags_and_image_pairs([doctags], [image])
    doc = DoclingDocument.load_from_doctags(doctags_doc)
    exp = "tests/data/doc/doc_with_kv.dt.json"
    verify(
        exp_file=exp,
        actual=doc.export_to_dict(),
    )


def test_multipage_doctags_load():
    with Path("tests/data/doc/2206.01062.yaml.dt").open() as file:
        doctags = file.read()
    doctags_doc = DocTagsDocument.from_multipage_doctags_and_images(doctags, None)
    doc = DoclingDocument.load_from_doctags(doctags_doc)
    exp = "tests/data/doc/2206.01062.yaml.dt.json"
    verify(
        exp_file=exp,
        actual=doc.export_to_dict(),
    )


def test_doctags_chart():
    doctags_doc = DocTagsDocument.from_doctags_and_image_pairs(
        [Path("tests/data/doc/barchart.dt")],
        [Path("tests/data/doc/barchart.png")],
    )
    doc = DoclingDocument.load_from_doctags(doctags_doc)
    exp = "tests/data/doc/barchart.dt.out.json"
    verify(
        exp_file=exp,
        actual=doc.export_to_dict(),
    )


def test_doctags_table_provenances_and_captions():
    doctags_doc = DocTagsDocument.from_doctags_and_image_pairs(
        [Path("tests/data/doc/01030000000083.dt")],
        [Path("tests/data/doc/01030000000083.png")],
    )
    doc = DoclingDocument.load_from_doctags(doctags_doc)
    for table in doc.tables:
        assert len(table.prov) > 0
        assert len(table.captions) > 0


def test_doctags_picture_provenances_and_captions():
    doctags_doc = DocTagsDocument.from_doctags_and_image_pairs(
        [Path("tests/data/doc/01030000000111.dt")],
        [Path("tests/data/doc/01030000000111.png")],
    )
    doc = DoclingDocument.load_from_doctags(doctags_doc)
    for picture in doc.pictures:
        assert len(picture.prov) > 0
        assert len(picture.captions) > 0


def test_doctags_load_preserves_angle_brackets_in_text():
    # Regression for #618: text nodes containing a "<" followed by a later ">"
    # (e.g. statistical notation like "P < 0.05 ... P > 0.05") had the whole
    # span between the two characters silently deleted by extract_inner_text.
    original = "We found (r = -0.36, P < 0.05), but not (r = -0.08, P > 0.05), lending support."
    doctags = f"<doctag><text><loc_10><loc_10><loc_400><loc_20>{original}</text></doctag>"

    doctags_doc = DocTagsDocument.from_doctags_and_image_pairs([doctags], None)
    doc = DoclingDocument.load_from_doctags(doctags_doc)

    assert [t.text for t in doc.texts] == [original]


def test_doctags_inline():
    src_path = Path("tests/data/doc/2408.09869v3_enriched.dt")
    with open(src_path) as f:
        doctags = f.read()
    doc = DoclingDocument.load_from_json("tests/data/doc/2408.09869v3_enriched.json")

    doctags_doc = DocTagsDocument.from_multipage_doctags_and_images(
        doctags=doctags,
        images=[pil_img for p in doc.pages if (img_ref := doc.pages[p].image) and (pil_img := img_ref.pil_image)],
    )
    deser_doc = DoclingDocument.load_from_doctags(doctags_doc)
    exp = f"{src_path.parent / src_path.stem}.out.dt.json"
    verify(
        exp_file=exp,
        actual=deser_doc.export_to_dict(),
    )


@pytest.mark.parametrize(
    "label",
    [
        DocItemLabel.EMPTY_VALUE,
        DocItemLabel.FIELD_HEADING,
        DocItemLabel.FIELD_KEY,
        DocItemLabel.FIELD_VALUE,
        DocItemLabel.FIELD_HINT,
        DocItemLabel.MARKER,
    ],
    ids=lambda label: label.value,
)
def test_doctags_round_trip_form_text_labels(label: DocItemLabel) -> None:
    doc = DoclingDocument(name="t")
    doc.add_text(label=label, text="payload")

    doctags = doc.export_to_doctags()
    loaded = DoclingDocument.load_from_doctags(DocTagsDocument.from_doctags_and_image_pairs([doctags], [None]))

    assert [(item.label, item.text) for item in loaded.texts] == [(label, "payload")]


def test_doctags_load_field_region_structure() -> None:
    doctags = (
        "<doctag><field_region><field_heading>Section</field_heading>"
        "<field_item><field_key>Name</field_key><field_value>Alice</field_value>"
        "<field_hint>hint</field_hint></field_item></field_region></doctag>"
    )
    loaded = DoclingDocument.load_from_doctags(DocTagsDocument.from_doctags_and_image_pairs([doctags], [None]))

    assert len(loaded.field_regions) == 1
    assert len(loaded.field_items) == 1
    assert loaded.field_items[0].parent.cref == loaded.field_regions[0].self_ref
    assert [(item.label, item.text) for item in loaded.texts] == [
        (DocItemLabel.FIELD_HEADING, "Section"),
        (DocItemLabel.FIELD_KEY, "Name"),
        (DocItemLabel.FIELD_VALUE, "Alice"),
        (DocItemLabel.FIELD_HINT, "hint"),
    ]
    assert loaded.texts[1].parent.cref == loaded.field_items[0].self_ref


def test_doctags_load_track_cues() -> None:
    doctags = "<doctag><track><text>cue one</text><text>cue two</text></track></doctag>"
    loaded = DoclingDocument.load_from_doctags(DocTagsDocument.from_doctags_and_image_pairs([doctags], [None]))

    assert len(loaded.tracks) == 1
    assert [item.text for item in loaded.texts] == ["cue one", "cue two"]
    assert all(item.parent.cref == loaded.tracks[0].self_ref for item in loaded.texts)


def test_doctags_load_empty_value_and_marker() -> None:
    doctags = "<doctag><text>before</text><marker>1.</marker><empty_value></empty_value></doctag>"
    loaded = DoclingDocument.load_from_doctags(DocTagsDocument.from_doctags_and_image_pairs([doctags], [None]))

    assert [(item.label, item.text) for item in loaded.texts] == [
        (DocItemLabel.TEXT, "before"),
        (DocItemLabel.MARKER, "1."),
        (DocItemLabel.EMPTY_VALUE, ""),
    ]


def test_doctags_load_grading_scale() -> None:
    doctags = "<doctag><grading_scale>1 | 2 | 3 | 4 | 5</grading_scale></doctag>"
    loaded = DoclingDocument.load_from_doctags(DocTagsDocument.from_doctags_and_image_pairs([doctags], [None]))

    assert [(item.label, item.text) for item in loaded.texts] == [
        (DocItemLabel.GRADING_SCALE, "1 | 2 | 3 | 4 | 5"),
    ]


def test_doctags_load_nested_picture_does_not_crash() -> None:
    doctags = (
        "<doctag><field_region><field_key>Name</field_key>"
        "<picture><loc_10><loc_20><loc_30><loc_40></picture></field_region></doctag>"
    )
    loaded = DoclingDocument.load_from_doctags(DocTagsDocument.from_doctags_and_image_pairs([doctags], [None]))

    assert len(loaded.field_regions) == 1
    assert [(item.label, item.text) for item in loaded.texts] == [(DocItemLabel.FIELD_KEY, "Name")]


def test_doctags_load_nested_section_header_and_formula() -> None:
    doctags = (
        "<doctag><field_region><section_header_level_1>Section</section_header_level_1>"
        "<formula>x + y</formula></field_region></doctag>"
    )
    loaded = DoclingDocument.load_from_doctags(DocTagsDocument.from_doctags_and_image_pairs([doctags], [None]))

    assert len(loaded.field_regions) == 1
    assert [(item.label, item.text) for item in loaded.texts] == [
        (DocItemLabel.SECTION_HEADER, "Section"),
        (DocItemLabel.FORMULA, "x + y"),
    ]
    assert all(item.parent.cref == loaded.field_regions[0].self_ref for item in loaded.texts)


def test_doctags_load_container_inside_inline_does_not_crash() -> None:
    doctags = (
        "<doctag><inline><text>before</text><field_item><field_value>x</field_value></field_item></inline></doctag>"
    )
    loaded = DoclingDocument.load_from_doctags(DocTagsDocument.from_doctags_and_image_pairs([doctags], [None]))

    assert [(item.label, item.text) for item in loaded.texts] == [(DocItemLabel.TEXT, "before")]
