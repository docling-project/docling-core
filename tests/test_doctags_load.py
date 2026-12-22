import json
from pathlib import Path

import pytest
from PIL import Image as PILImage

from docling_core.types.doc import CodeItem, CodeLanguageLabel, DocItemLabel, DoclingDocument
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


@pytest.mark.parametrize("caption_text", ["Listing 1: Hello world.", "Listing 1:\nHello world."])
def test_doctags_code_caption_is_not_code_text(caption_text):
    doctags = (
        "<doctag><code><loc_50><loc_150><loc_450><loc_300><_Python_>print('hello')"
        f"<caption><loc_50><loc_310><loc_450><loc_350>{caption_text}</caption>"
        "<footnote><loc_50><loc_360><loc_450><loc_380>Footnote.</footnote></code></doctag>"
    )
    doctags_doc = DocTagsDocument.from_doctags_and_image_pairs([doctags], None)
    doc = DoclingDocument.load_from_doctags(doctags_doc)

    code = next(t for t in doc.texts if isinstance(t, CodeItem))
    assert code.text == "print('hello')"
    assert code.code_language == CodeLanguageLabel.PYTHON
    assert code.prov[0].bbox.as_tuple() == pytest.approx((0.1, 0.3, 0.9, 0.6))

    captions = [ref.resolve(doc) for ref in code.captions]
    assert [c.text for c in captions] == [caption_text]
    assert captions[0].label == DocItemLabel.CAPTION
    assert captions[0].parent.cref == code.self_ref
    assert captions[0].prov[0].bbox.as_tuple() == pytest.approx((0.1, 0.62, 0.9, 0.7))
    assert [ref.resolve(doc).text for ref in code.footnotes] == ["Footnote."]

    # The caption survives an export/load round trip exactly once.
    exported = doc.export_to_doctags()
    assert exported.count(caption_text) == 1
    reloaded = DoclingDocument.load_from_doctags(DocTagsDocument.from_doctags_and_image_pairs([exported], None))
    reloaded_code = next(t for t in reloaded.texts if isinstance(t, CodeItem))
    assert reloaded_code.text == "print('hello')"
    assert [ref.resolve(reloaded).text for ref in reloaded_code.captions] == [caption_text]


def test_doctags_code_keeps_every_caption_out_of_code_text():
    doctags = (
        "<doctag><code><loc_50><loc_150><loc_450><loc_300><_Python_>x=1"
        "<caption>C1</caption><caption>C2</caption><caption>C3</caption></code></doctag>"
    )
    doc = DoclingDocument.load_from_doctags(DocTagsDocument.from_doctags_and_image_pairs([doctags], None))

    code = next(t for t in doc.texts if isinstance(t, CodeItem))
    assert code.text == "x=1"
    assert [ref.resolve(doc).text for ref in code.captions] == ["C1", "C2", "C3"]


def test_doctags_code_caption_markup_inside_code_stays_code():
    # The serializer writes code text unescaped, so `<caption>` markup that is part of
    # the code must not be taken as a caption; only the trailing captions are.
    doc = DoclingDocument(name="t")
    doc.add_code(text='print("<caption>hi</caption>")', code_language=CodeLanguageLabel.PYTHON)
    doc.add_code(text='x = "<caption>c1</caption>" + y', code_language=CodeLanguageLabel.PYTHON)
    reloaded = DoclingDocument.load_from_doctags(
        DocTagsDocument.from_doctags_and_image_pairs([doc.export_to_doctags()], None)
    )

    codes = [t for t in reloaded.texts if isinstance(t, CodeItem)]
    assert [c.text for c in codes] == ['print("hi")', 'x = "c1" + y']
    assert all(not c.captions for c in codes)
    assert not [t for t in reloaded.texts if t.label == DocItemLabel.CAPTION]
