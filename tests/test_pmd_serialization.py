import base64
import io
import logging
import re
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import AnyUrl, ValidationError

from docling_core.transforms.serializer.markdown import MarkdownDocSerializer, MarkdownParams
from docling_core.transforms.serializer.pmd import PmdDocSerializer, PmdParams
from docling_core.types.doc import (
    BoundingBox,
    CodeLanguageLabel,
    ContentLayer,
    CoordOrigin,
    DescriptionAnnotation,
    DocItemLabel,
    DoclingDocument,
    Formatting,
    GroupLabel,
    ImageRef,
    ImageRefMode,
    KeywordsMetaField,
    LanguageMetaField,
    PictureMeta,
    ProvenanceItem,
    RichTableCell,
    Size,
    SummaryMetaField,
    TableCell,
    TableData,
    TabularChartMetaField,
    TrackSource,
)
from docling_core.types.doc.common.meta import HumanLanguageLabel
from docling_core.types.doc.document import (
    BaseMeta,
    DescriptionMetaField,
    FloatingMeta,
    GraphData,
    PictureClassificationClass,
    PictureClassificationData,
    PictureMoleculeData,
    PictureTabularChartData,
)

from .test_data_gen_flag import GEN_TEST_DATA

DATA_DIR = Path("./tests/data/doc")
PMD_LOGGER = "docling_core.transforms.serializer.pmd"
EMPTY_DOCUMENT = "%PMD-0.1\n%PMD:meta\n%PMD:body\n%PMD:end\n"
BOLD = Formatting(bold=True)
ITALIC = Formatting(italic=True)
BOLD_ITALIC = Formatting(bold=True, italic=True)
FIELD_NAME_RE = re.compile(r"[a-z][a-z0-9-]*")
ASSET_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")
FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
DIRECTIVE_NAME_RE = re.compile(r":(field|check)\{name=([^} ]+)\}")
ASSET_TARGET_RE = re.compile(r"\]\(asset:([^)\s]+)\)")


def language(code: str) -> LanguageMetaField:
    return LanguageMetaField(code=HumanLanguageLabel(code))


def new_doc(name: str = "") -> DoclingDocument:
    return DoclingDocument(name=name)


def serialize(doc: DoclingDocument, **params) -> str:
    return PmdDocSerializer(doc=doc, params=PmdParams(**params)).serialize().text


def split_sections(text: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    for line in text.split("\n"):
        if line.startswith("%PMD"):
            sections.append((line, []))
        else:
            sections[-1][1].append(line)
    return sections


def section_lines(text: str, marker: str) -> list[str]:
    for head, lines in split_sections(text):
        if head == marker:
            return lines
    raise AssertionError(f"no section {marker!r} in {text!r}")


def body_of(text: str) -> str:
    lines = section_lines(text, "%PMD:body")
    return "\n".join(lines).rstrip("\n")


def body(doc: DoclingDocument, **params) -> str:
    return body_of(serialize(doc, **params))


def markers_of(text: str) -> list[str]:
    return [line.split(" ")[0] for line, _ in split_sections(text)]


def assets_of(text: str) -> dict[str, tuple[str, str]]:
    assets = {}
    for head, lines in split_sections(text):
        if head.startswith("%PMD:asset "):
            _, asset_id, media_type, encoding = head.split(" ")
            assert encoding == "base64"
            assets[asset_id] = (media_type, "".join(lines))
    return assets


def form_of(text: str) -> dict[str, str]:
    entries = {}
    for head, lines in split_sections(text):
        if head == "%PMD:form":
            for line in lines:
                if line:
                    name, _, value = line.partition(": ")
                    assert name not in entries
                    entries[name] = value
    return entries


def body_without_code(body_text: str) -> str:
    kept = []
    fence = None
    for line in body_text.split("\n"):
        match = FENCE_RE.match(line)
        if fence is None and match:
            fence = match.group(1)
        elif fence is not None and match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence):
            fence = None
        elif fence is None:
            kept.append(line)
    return "\n".join(kept)


def assert_consistent(text: str) -> None:
    assert "\r" not in text
    assert "\ufeff" not in text
    assert text.startswith("%PMD-0.1\n%PMD:meta\n")
    assert text.endswith("\n%PMD:end\n")
    assert not text.endswith("\n\n")
    markers = markers_of(text)
    assert markers[0] == "%PMD-0.1"
    assert markers[1:3] == ["%PMD:meta", "%PMD:body"]
    assert markers[-1] == "%PMD:end"
    middle = markers[3:-1]
    assets = [marker for marker in middle if marker == "%PMD:asset"]
    assert middle == assets + (["%PMD:form"] if "%PMD:form" in middle else [])
    meta_lines = [line for line in section_lines(text, "%PMD:meta") if line]
    assert all(re.fullmatch(r"[a-z][a-z0-9-]*: \S.*", line) for line in meta_lines)
    assert [line for line in meta_lines if line.startswith("title: ")].__len__() <= 1

    assets_by_id = assets_of(text)
    assert len(assets_by_id) == len(assets)
    for asset_id, (media_type, data) in assets_by_id.items():
        assert ASSET_ID_RE.fullmatch(asset_id)
        assert re.fullmatch(r"image/[a-z0-9.+-]+", media_type)
        assert base64.b64decode(data, validate=True)

    raw_visible = body_without_code(body_of(text))
    assert not re.search(r"^%PMD:", raw_visible, flags=re.MULTILINE)
    visible = re.sub(r"\\.", "", raw_visible)
    referenced = set(ASSET_TARGET_RE.findall(visible))
    assert referenced == set(assets_by_id)
    assert not re.search(r"!\[[^\]]*\]\((?!asset:)", visible)

    names = [match.group(2) for match in DIRECTIVE_NAME_RE.finditer(visible)]
    assert len(names) == len(set(names))
    assert all(FIELD_NAME_RE.fullmatch(name) for name in names)
    entries = form_of(text)
    assert set(entries) <= set(names)
    for name, value in entries.items():
        assert value == value.strip()
        assert "\n" not in value
        if name.startswith("check-"):
            assert value in ("yes", "no")


def make_png(color: tuple[int, int, int] = (255, 0, 0), size: tuple[int, int] = (4, 4)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return buffer.getvalue()


def png_base64(color: tuple[int, int, int] = (255, 0, 0), size: tuple[int, int] = (4, 4)) -> str:
    return base64.b64encode(make_png(color, size)).decode("ascii")


def image_ref(uri: str | AnyUrl | Path, mimetype: str = "image/png", size: int = 4) -> ImageRef:
    if isinstance(uri, str):
        uri = AnyUrl(uri)
    return ImageRef(mimetype=mimetype, dpi=72, size=Size(width=size, height=size), uri=uri)


def data_image(color: tuple[int, int, int] = (255, 0, 0)) -> ImageRef:
    return image_ref(f"data:image/png;base64,{png_base64(color)}")


def provenance(page_no: int, bbox: BoundingBox | None = None) -> ProvenanceItem:
    return ProvenanceItem(
        page_no=page_no,
        bbox=bbox or BoundingBox(l=0, t=0, r=1, b=1, coord_origin=CoordOrigin.TOPLEFT),
        charspan=(0, 1),
    )


def cell(
    text: str,
    row: int,
    col: int,
    *,
    row_span: int = 1,
    col_span: int = 1,
    header: bool = False,
    row_header: bool = False,
    fillable: bool = False,
    ref=None,
) -> TableCell:
    fields: dict[str, Any] = {
        "text": text,
        "start_row_offset_idx": row,
        "end_row_offset_idx": row + row_span,
        "start_col_offset_idx": col,
        "end_col_offset_idx": col + col_span,
        "column_header": header,
        "row_header": row_header,
        "fillable": fillable,
    }
    if ref is not None:
        return RichTableCell(ref=ref.get_ref(), **fields)
    return TableCell(**fields)


def add_table(doc: DoclingDocument, cells: list[TableCell], rows: int, cols: int, **kwargs):
    return doc.add_table(data=TableData(num_rows=rows, num_cols=cols, table_cells=cells), **kwargs)


def add_text(doc: DoclingDocument, text: str, **kwargs):
    return doc.add_text(label=DocItemLabel.TEXT, text=text, **kwargs)


def add_runs(doc: DoclingDocument, runs: list, parent=None):
    group = doc.add_inline_group(parent=parent)
    for run in runs:
        text, formatting, link = (tuple(run) + (None, None))[:3] if isinstance(run, tuple) else (run, None, None)
        add_text(doc, text, parent=group, formatting=formatting, hyperlink=link)
    return group


def add_items(doc: DoclingDocument, items: list, parent=None, enumerated: bool = False):
    group = doc.add_list_group(parent=parent)
    created = []
    for item in items:
        text, marker = item if isinstance(item, tuple) else (item, None)
        created.append(doc.add_list_item(text=text, parent=group, enumerated=enumerated, marker=marker))
    return group, created


def field_form(doc: DoclingDocument, key: str, value: str | None, *, kind="fillable", region=None, hint=None):
    region = region or doc.add_field_region()
    item = doc.add_field_item(parent=region)
    doc.add_field_key(text=key, parent=item)
    if value is not None:
        doc.add_field_value(text=value, parent=item, kind=kind)
    if hint:
        doc.add_field_hint(text=hint, parent=item)
    return region


def verify_golden(exp_file: Path, actual: str) -> None:
    if GEN_TEST_DATA:
        exp_file.parent.mkdir(parents=True, exist_ok=True)
        with open(exp_file, "w", encoding="utf-8", newline="") as fp:
            fp.write(actual)
        return
    assert exp_file.exists(), f"golden file {exp_file} is missing; set DOCLING_GEN_TEST_DATA=1 to create it"
    with open(exp_file, encoding="utf-8", newline="") as fp:
        expected = fp.read()
    assert expected == actual
    assert_consistent(actual)


GOLDEN_SOURCES = [
    "activities.json",
    "inline_and_formatting.yaml",
    "dummy_doc.yaml",
    "polymers.json",
    "2408.09869v3_enriched.json",
    "field_region_kv/input.json",
    "field_region_kv_invoice/input.json",
]


def golden_path(source: str) -> Path:
    stem = Path(source)
    if stem.name == "input.json":
        return DATA_DIR / f"{stem.parent.name}.gt.pmd"
    return DATA_DIR / stem.with_suffix(".gt.pmd").name


def load_source(source: str) -> DoclingDocument:
    path = DATA_DIR / source
    if path.suffix == ".json":
        return DoclingDocument.load_from_json(path)
    return DoclingDocument.load_from_yaml(path)


@pytest.mark.parametrize("source", GOLDEN_SOURCES)
def test_golden_files(source: str):
    doc = load_source(source)
    verify_golden(golden_path(source), serialize(doc))


def test_golden_constructed_doc(sample_doc: DoclingDocument):
    verify_golden(DATA_DIR / "construct_doc.gt.pmd", serialize(sample_doc, image_mode=ImageRefMode.PLACEHOLDER))


def test_constructed_doc_embeds_its_runtime_image(sample_doc: DoclingDocument):
    text = serialize(sample_doc)
    assert_consistent(text)
    assert_consistent(serialize(sample_doc, image_mode=ImageRefMode.PLACEHOLDER))
    assert list(assets_of(text)) == ["picture-1"]
    media_type, data = assets_of(text)["picture-1"]
    assert media_type == "image/png"
    with Image.open(io.BytesIO(base64.b64decode(data))) as image:
        assert image.size == (64, 64)
        assert image.convert("RGB").getcolors() == [(64 * 64, (0, 0, 0))]
    assert body_of(text).count("(asset:picture-1)") == 1


def test_golden_constructed_rich_table_doc(rich_table_doc: DoclingDocument):
    verify_golden(DATA_DIR / "construct_rich_table_doc.gt.pmd", serialize(rich_table_doc))


def test_missing_golden_file_fails(tmp_path: Path):
    if GEN_TEST_DATA:
        pytest.skip("golden files are being generated")
    with pytest.raises(AssertionError, match="is missing"):
        verify_golden(tmp_path / "absent.gt.pmd", EMPTY_DOCUMENT)


def test_golden_comparison_is_exact(tmp_path: Path):
    if GEN_TEST_DATA:
        pytest.skip("golden files are being generated")
    golden = tmp_path / "doc.gt.pmd"
    with open(golden, "w", encoding="utf-8", newline="") as fp:
        fp.write(EMPTY_DOCUMENT.rstrip("\n"))
    with pytest.raises(AssertionError):
        verify_golden(golden, EMPTY_DOCUMENT)
    with open(golden, "w", encoding="utf-8", newline="") as fp:
        fp.write(EMPTY_DOCUMENT.replace("\n", "\r\n"))
    with pytest.raises(AssertionError):
        verify_golden(golden, EMPTY_DOCUMENT)


CORPUS = [
    "2106.09680v1.json",
    "2206.01062-1.0.0.json",
    "2206.01062.yaml",
    "2311.18481v1.json",
    "2408.09869_p1.json",
    "2408.09869v5_enriched_summary.json",
    "2408.09869v5_hierarchical_enriched_summary.json",
    "2501.17887v1.json",
    "barchart.json",
    "checkboxes.json",
    "concatenated.json",
    "cross_column_list/input.json",
    "cross_page_list/input.json",
    "cross_page_lists.json",
    "cross_page_paragraph/input.json",
    "cross_page_table/input.json",
    "ddoc_0.json",
    "docitem_comments_field.out.yaml",
    "docitem_comments_multiple.out.yaml",
    "dummy_doc_2.yaml",
    "dummy_doc_with_meta.yaml",
    "field_region_kv_migration/input.json",
    "flattened.json",
    "group_with_metadata.yaml",
    "hierarchized.json",
    "kv.out.json",
    "kv_advanced_inline.out.json",
    "kv_form_with_table.out.json",
    "kv_invoice.out.json",
    "kv_nested.out.json",
    "kv_post_migration.out.json",
    "kv_pre_migration.out.json",
    "kv/01d07afe1cb54ecd23eedfe4d91b81dd88e61bf4e0dbe2467784db4177a6c691/input.json",
    "kv/08212053e2db1a70dd60a4f85650ceb33d7519af34f502e3ac894389d76663d6/input.json",
    "kv/587558a074858891bdf1d625a9e9fce4ea116ac61bd276d86a069697744b62a4/input.json",
    "misplaced_list_items.yaml",
    "multi_captions_footnotes.json",
    "multi_page_roundtrip/input.json",
    "multiple_comments.out.yaml",
    "page_with_pic.dt.json",
    "picture_molecule_meta/input.json",
    "polymers.json",
    "referenced_caption/input.json",
    "rich_table.out.yaml",
    "rich_table_item_ins_norm_1.out.yaml",
    "roundtrip_list_item_with_inline_deserialized.yaml",
    "table_footnotes_496.json",
    "virtual_text_list/input.json",
    "virtual_text_table/input.json",
    "webvtt_example_01.json",
    "webvtt_example_03.json",
    "webvtt_example_05.json",
]


@pytest.mark.parametrize("source", CORPUS)
def test_existing_documents_serialize_to_consistent_containers(source: str):
    doc = load_source(source)
    text = serialize(doc)
    assert_consistent(text)
    assert text == serialize(doc)


def test_empty_document_is_a_minimal_container():
    assert serialize(new_doc()) == EMPTY_DOCUMENT


def test_container_order_and_trailing_newline():
    doc = new_doc("Order")
    add_text(doc, "intro")
    doc.add_picture(image=data_image())
    field_form(doc, "Name", "Ada")
    text = serialize(doc)
    assert markers_of(text) == [
        "%PMD-0.1",
        "%PMD:meta",
        "%PMD:body",
        "%PMD:asset",
        "%PMD:form",
        "%PMD:end",
    ]
    assert text.startswith("%PMD-0.1\n%PMD:meta\ntitle: Order\n%PMD:body\nintro\n")
    assert text.endswith("%PMD:end\n")
    assert not text.endswith("%PMD:end\n\n")
    assert "\r" not in text
    assert_consistent(text)


def test_container_without_assets_or_form_has_only_meta_body_end():
    doc = new_doc("Plain")
    add_text(doc, "hello")
    assert serialize(doc) == "%PMD-0.1\n%PMD:meta\ntitle: Plain\n%PMD:body\nhello\n%PMD:end\n"


def test_title_comes_from_the_first_title_item():
    doc = new_doc("Fallback name")
    doc.add_title(text="First *title*")
    doc.add_title(text="Second")
    text = serialize(doc)
    assert section_lines(text, "%PMD:meta") == ["title: First *title*"]
    assert body_of(text) == "# First \\*title\\* {.title}\n\n# Second {.title}"


def test_title_falls_back_to_document_name_and_may_be_absent():
    doc = new_doc("Just a name")
    add_text(doc, "x")
    assert section_lines(serialize(doc), "%PMD:meta") == ["title: Just a name"]
    nameless = new_doc("")
    add_text(nameless, "x")
    assert section_lines(serialize(nameless), "%PMD:meta") == []


def test_title_skips_empty_titles_and_filtered_ones():
    doc = new_doc("Name")
    doc.add_title(text="   ")
    doc.add_title(text="Real")
    assert section_lines(serialize(doc), "%PMD:meta") == ["title: Real"]
    assert section_lines(serialize(doc, labels={DocItemLabel.TEXT}), "%PMD:meta") == ["title: Name"]


def test_body_meta_goes_into_the_meta_section():
    doc = new_doc("Doc")
    doc.body.meta = BaseMeta(
        language=language("en"),
        summary=SummaryMetaField(text="A summary\nover two lines"),
        keywords=KeywordsMetaField(values=["alpha", "beta gamma"]),
    )
    add_text(doc, "text")
    text = serialize(doc)
    assert text == (
        "%PMD-0.1\n%PMD:meta\ntitle: Doc\nlang: en\nsubject: A summary over two lines\n"
        "keyword: alpha\nkeyword: beta gamma\n%PMD:body\ntext\n%PMD:end\n"
    )
    assert text.index("lang: en") < text.index("%PMD:body")
    assert text.count("%PMD:end") == 1
    assert text.endswith("%PMD:end\n")


def test_body_meta_respects_meta_filters():
    doc = new_doc("Doc")
    doc.body.meta = BaseMeta(language=language("en"), summary=SummaryMetaField(text="Sum"))
    assert section_lines(serialize(doc, blocked_meta_names={"language"}), "%PMD:meta") == [
        "title: Doc",
        "subject: Sum",
    ]
    assert section_lines(serialize(doc, allowed_meta_names={"language"}), "%PMD:meta") == [
        "title: Doc",
        "lang: en",
    ]


def test_body_language_is_not_repeated_on_children_of_the_same_language():
    doc = new_doc("Doc")
    doc.body.meta = BaseMeta(language=language("en"))
    heading = doc.add_heading(text="Same", level=1)
    heading.meta = BaseMeta(language=language("en"))
    paragraph = add_text(doc, "Same too")
    paragraph.meta = BaseMeta(language=language("en"))
    assert body_of(serialize(doc)) == "## Same\n\nSame too"


def test_item_fragments_have_no_container():
    doc = new_doc("Doc")
    paragraph = add_text(doc, "Fragment *text*")
    group, _ = add_items(doc, ["a", "b"])
    picture = doc.add_picture(image=data_image())
    table = add_table(doc, [cell("h", 0, 0, header=True), cell("v", 1, 0)], 2, 1)
    field_form(doc, "Name", "Ada")
    serializer = PmdDocSerializer(doc=doc)
    assert serializer.serialize(item=paragraph).text == "Fragment \\*text\\*"
    assert serializer.serialize(item=group).text == "- a\n- b"
    assert serializer.serialize(item=table).text == "| h |\n| --- |\n| v |"
    assert serializer.serialize(item=picture).text == "![](asset:picture-0)"
    for item in (paragraph, group, picture, table):
        assert "%PMD" not in serializer.serialize(item=item).text


def test_fragments_do_not_disturb_the_next_full_export():
    doc = new_doc("Doc")
    paragraph = add_text(doc, "x")
    doc.add_picture(image=data_image())
    serializer = PmdDocSerializer(doc=doc)
    first = serializer.serialize().text
    serializer.serialize(item=paragraph)
    assert serializer.serialize().text == first
    assert serializer.serialize(item=doc.body).text == first


def test_repeated_calls_give_identical_output(sample_doc: DoclingDocument):
    serializer = PmdDocSerializer(doc=sample_doc)
    first = serializer.serialize().text
    second = serializer.serialize().text
    fresh = PmdDocSerializer(doc=sample_doc).serialize().text
    assert first == second == fresh
    assert first.count("%PMD:end") == 1
    assert_consistent(first)


def test_repeated_calls_with_assets_and_form_entries():
    doc = new_doc("Doc")
    doc.add_picture(image=data_image())
    doc.add_text(label=DocItemLabel.CHECKBOX_SELECTED, text="ticked")
    field_form(doc, "Name", "Ada")
    serializer = PmdDocSerializer(doc=doc)
    outputs = [serializer.serialize().text for _ in range(3)]
    assert len(set(outputs)) == 1
    assert len(assets_of(outputs[0])) == 1
    assert len(form_of(outputs[0])) == 2


def test_serialization_result_text_is_exported_unchanged_by_params_override():
    doc = new_doc("Doc")
    add_text(doc, "x")
    serializer = PmdDocSerializer(doc=doc)
    assert serializer.serialize(include_page_breaks=False).text == serializer.serialize().text


def test_default_layers_exclude_furniture_invisible_and_notes():
    doc = new_doc("Doc")
    add_text(doc, "body text")
    doc.add_text(label=DocItemLabel.PAGE_HEADER, text="HEADER", content_layer=ContentLayer.FURNITURE)
    add_text(doc, "hidden", content_layer=ContentLayer.INVISIBLE)
    add_text(doc, "speaker notes", content_layer=ContentLayer.NOTES)
    doc.add_picture(image=data_image(), content_layer=ContentLayer.FURNITURE)
    text = serialize(doc)
    assert body_of(text) == "body text"
    assert "%PMD:asset" not in text
    assert body_of(serialize(doc, layers=set(ContentLayer))).split("\n\n")[:4] == [
        "body text",
        "HEADER",
        "hidden",
        "speaker notes",
    ]


def test_params_defaults():
    params = PmdParams()
    assert params.layers == {ContentLayer.BODY}
    assert params.image_mode == ImageRefMode.EMBEDDED
    assert params.include_page_breaks is False
    assert params.enable_chart_tables is True
    for label in (
        DocItemLabel.FIELD_HEADING,
        DocItemLabel.FIELD_KEY,
        DocItemLabel.FIELD_VALUE,
        DocItemLabel.FIELD_HINT,
        DocItemLabel.EMPTY_VALUE,
        DocItemLabel.MARKER,
        DocItemLabel.HANDWRITTEN_TEXT,
        DocItemLabel.CHECKBOX_SELECTED,
        DocItemLabel.CHECKBOX_UNSELECTED,
    ):
        assert label in params.labels


def test_referenced_images_are_rejected_in_params():
    with pytest.raises(ValidationError, match="external images"):
        PmdParams(image_mode=ImageRefMode.REFERENCED)
    assert PmdParams(image_mode=ImageRefMode.PLACEHOLDER).image_mode == ImageRefMode.PLACEHOLDER
    assert PmdParams(image_mode=ImageRefMode.EMBEDDED).image_mode == ImageRefMode.EMBEDDED


def test_referenced_images_are_rejected_per_call():
    doc = new_doc("Doc")
    doc.add_picture(image=data_image())
    serializer = PmdDocSerializer(doc=doc)
    with pytest.raises(ValidationError, match="external images"):
        serializer.serialize(image_mode=ImageRefMode.REFERENCED)
    with pytest.raises(ValidationError):
        serializer.serialize(item=doc.pictures[0], image_mode=ImageRefMode.REFERENCED)
    assert "%PMD:asset picture-0" in serializer.serialize().text


def test_page_filter_leaves_no_orphan_assets_or_form_entries():
    doc = new_doc("Doc")
    doc.add_page(page_no=1, size=Size(width=10, height=10))
    doc.add_page(page_no=2, size=Size(width=10, height=10))
    add_text(doc, "page one text", prov=provenance(1))
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Pic cap", prov=provenance(2))
    doc.add_picture(image=data_image((1, 2, 3)), caption=caption, prov=provenance(2))
    doc.add_picture(image=data_image((4, 5, 6)), prov=provenance(1))
    doc.add_text(label=DocItemLabel.CHECKBOX_SELECTED, text="box on page two", prov=provenance(2))
    doc.add_text(label=DocItemLabel.CHECKBOX_UNSELECTED, text="box on page one", prov=provenance(1))
    table_caption = doc.add_text(label=DocItemLabel.CAPTION, text="Tbl cap", prov=provenance(1))
    add_table(
        doc,
        [cell("h", 0, 0, header=True), cell("typed", 1, 0, fillable=True)],
        2,
        1,
        caption=table_caption,
        prov=provenance(1),
    )
    add_text(doc, "page two text", prov=provenance(2))

    everything = serialize(doc)
    assert set(assets_of(everything)) == {"picture-0", "picture-1"}
    assert_consistent(everything)

    first = serialize(doc, pages={1})
    assert_consistent(first)
    assert set(assets_of(first)) == {"picture-1"}
    assert form_of(first) == {"check-3": "no", "table-0-r1-c0": "typed"}
    assert "page two" not in first
    assert "Pic cap" not in first

    second = serialize(doc, pages={2})
    assert_consistent(second)
    assert set(assets_of(second)) == {"picture-0"}
    assert form_of(second) == {"check-2": "yes"}
    assert "page one" not in second
    assert "Tbl cap" not in second

    assert body_of(serialize(doc, pages={3})) == ""
    assert serialize(doc, pages={3}) == "%PMD-0.1\n%PMD:meta\ntitle: Doc\n%PMD:body\n%PMD:end\n"


def test_label_filter_leaves_no_orphan_assets_or_form_entries():
    doc = new_doc("")
    add_text(doc, "kept")
    doc.add_picture(image=data_image())
    doc.add_text(label=DocItemLabel.CHECKBOX_SELECTED, text="box")
    add_table(doc, [cell("h", 0, 0, header=True), cell("v", 1, 0, fillable=True)], 2, 1)
    only_text = serialize(doc, labels={DocItemLabel.TEXT})
    assert only_text == "%PMD-0.1\n%PMD:meta\n%PMD:body\nkept\n%PMD:end\n"
    assert_consistent(only_text)
    no_picture = serialize(doc, labels={DocItemLabel.TEXT, DocItemLabel.TABLE, DocItemLabel.CHECKBOX_SELECTED})
    assert assets_of(no_picture) == {}
    assert set(form_of(no_picture)) == {"check-1", "table-0-r1-c0"}
    assert_consistent(no_picture)


def test_start_and_stop_filters_leave_no_orphans():
    doc = new_doc("Doc")
    add_text(doc, "zero")
    doc.add_picture(image=data_image((9, 9, 9)))
    doc.add_text(label=DocItemLabel.CHECKBOX_SELECTED, text="box")
    doc.add_picture(image=data_image((8, 8, 8)))
    add_text(doc, "four")
    early = serialize(doc, stop_idx=2)
    assert body_of(early) == "zero"
    assert assets_of(early) == {}
    assert form_of(early) == {}
    assert_consistent(early)
    windows = [(0, 2), (1, 3), (1, 4), (2, 5), (3, 5), (4, 9), (5, 9), (0, 0)]
    for start, stop in windows:
        windowed = serialize(doc, start_idx=start, stop_idx=stop)
        assert_consistent(windowed)
        assert set(assets_of(windowed)) == set(ASSET_TARGET_RE.findall(body_of(windowed)))
        assert set(form_of(windowed)) <= {"check-1"}
    late = serialize(doc, start_idx=2)
    assert "zero" not in late
    assert "four" in late
    assert form_of(late) == {"check-1": "yes"}
    assert serialize(doc, start_idx=1, stop_idx=3).count("%PMD:asset") == 1


def test_excluded_table_and_picture_keep_their_captions():
    doc = new_doc("")
    picture_caption = doc.add_text(label=DocItemLabel.CAPTION, text="Pic caption")
    doc.add_picture(image=data_image(), caption=picture_caption)
    table_caption = doc.add_text(label=DocItemLabel.CAPTION, text="Table caption")
    add_table(doc, [cell("h", 0, 0, header=True), cell("secret", 1, 0, fillable=True)], 2, 1, caption=table_caption)
    text = serialize(doc, labels={DocItemLabel.TEXT, DocItemLabel.CAPTION})
    assert text == "%PMD-0.1\n%PMD:meta\n%PMD:body\nPic caption\n\nTable caption\n%PMD:end\n"
    assert_consistent(text)


def test_excluded_table_footnotes_remain():
    doc = new_doc("Doc")
    note = doc.add_text(label=DocItemLabel.FOOTNOTE, text="A note")
    table = add_table(doc, [cell("h", 0, 0, header=True), cell("v", 1, 0)], 2, 1)
    table.footnotes.append(note.get_ref())
    assert body(doc, labels={DocItemLabel.TEXT, DocItemLabel.FOOTNOTE}) == "A note"
    assert body(doc) == "| h |\n| --- |\n| v |\n\nA note"


def test_data_uri_picture_is_embedded_as_base64_asset():
    doc = new_doc("Doc")
    doc.add_picture(image=data_image((10, 20, 30)))
    add_text(doc, "after")
    text = serialize(doc)
    assert body_of(text) == "![](asset:picture-0)\n\nafter"
    assert assets_of(text) == {"picture-0": ("image/png", png_base64((10, 20, 30)))}
    assert_consistent(text)


def test_asset_names_come_from_document_refs():
    doc = new_doc("Doc")
    doc.add_picture(image=data_image((1, 1, 1)))
    add_text(doc, "between")
    doc.add_picture(image=data_image((2, 2, 2)))
    text = serialize(doc)
    assert list(assets_of(text)) == ["picture-0", "picture-1"]
    assert body_of(text).count("asset:picture-1") == 1


def test_captioned_picture_becomes_a_figure_with_caption_as_alt_text():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="The *cap*")
    doc.add_picture(image=data_image(), caption=caption)
    assert body(doc) == "::: figure\n![The \\*cap\\*](asset:picture-0)\n\nThe \\*cap\\*\n:::"


def test_picture_description_is_the_alt_text_when_present():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Caption")
    picture = doc.add_picture(image=data_image(), caption=caption)
    picture.meta = PictureMeta(description=DescriptionMetaField(text="A red square"))
    assert body(doc) == "::: figure\n![A red square](asset:picture-0)\n\nCaption\n:::"


def test_placeholder_mode_leaves_images_out_but_keeps_text():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Cap")
    picture = doc.add_picture(image=data_image(), caption=caption)
    picture.meta = PictureMeta(description=DescriptionMetaField(text="Described"))
    text = serialize(doc, image_mode=ImageRefMode.PLACEHOLDER)
    assert body_of(text) == "Cap\n\nDescribed"
    assert "%PMD:asset" not in text
    assert "asset:" not in text


def test_non_base64_data_uri_is_reencoded_as_base64():
    doc = new_doc("Doc")
    svg = "<svg xmlns='http://www.w3.org/2000/svg'/>"
    uri = "data:image/svg+xml," + svg.replace("<", "%3C").replace(">", "%3E").replace(" ", "%20")
    doc.add_picture(image=image_ref(uri, mimetype="image/svg+xml"))
    text = serialize(doc)
    assert assets_of(text) == {"picture-0": ("image/svg+xml", base64.b64encode(svg.encode()).decode())}
    assert body_of(text) == "![](asset:picture-0)"
    assert_consistent(text)


def test_malformed_data_uri_drops_the_image_and_keeps_the_caption(caplog: pytest.LogCaptureFixture):
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Broken image")
    doc.add_picture(image=image_ref("data:image/png;base64,@@@@"), caption=caption)
    add_text(doc, "after")
    with caplog.at_level(logging.WARNING, logger=PMD_LOGGER):
        text = serialize(doc)
    assert body_of(text) == "Broken image\n\nafter"
    assert "%PMD:asset" not in text
    assert any("picture" in record.getMessage() or "pictures/0" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    "uri",
    [
        "data:text/html;base64,PGI+eDwvYj4=",
        "data:image/png;base64,",
        "data:image/png,",
    ],
    ids=["not-an-image", "empty-base64", "empty-payload"],
)
def test_unusable_data_uris_never_produce_an_asset(uri: str):
    doc = new_doc("Doc")
    doc.add_picture(image=image_ref(uri))
    add_text(doc, "after")
    text = serialize(doc)
    assert "%PMD:asset" not in text
    assert "asset:" not in text
    assert body_of(text) == "after"
    assert_consistent(text)


@pytest.mark.parametrize(
    "uri",
    [AnyUrl("https://example.org/a.png"), AnyUrl("file:///tmp/does-not-exist.png"), Path("/tmp/does-not-exist.png")],
    ids=["https", "file-uri", "plain-path"],
)
def test_images_without_embedded_data_are_left_out_with_a_warning(uri, caplog: pytest.LogCaptureFixture):
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Remote")
    doc.add_picture(image=image_ref(uri), caption=caption)
    with caplog.at_level(logging.WARNING, logger=PMD_LOGGER):
        text = serialize(doc)
    assert body_of(text) == "Remote"
    assert "%PMD:asset" not in text
    assert "left out" in caplog.text
    assert "does-not-exist" not in text
    assert "example.org" not in text
    assert_consistent(text)


def test_picture_without_any_image_keeps_only_text(caplog: pytest.LogCaptureFixture):
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="No image")
    doc.add_picture(caption=caption)
    doc.add_picture()
    add_text(doc, "after")
    with caplog.at_level(logging.WARNING, logger=PMD_LOGGER):
        text = serialize(doc)
    assert body_of(text) == "No image\n\nafter"
    assert_consistent(text)


def test_local_path_images_are_never_read(tmp_path: Path):
    image_path = tmp_path / "secret.png"
    image_path.write_bytes(make_png())
    doc = new_doc("Doc")
    doc.add_picture(image=image_ref(image_path))
    doc.add_picture(image=image_ref(AnyUrl(image_path.as_uri())))
    text = serialize(doc)
    assert "%PMD:asset" not in text
    assert "asset:" not in text
    assert str(tmp_path) not in text


def test_one_bad_image_never_aborts_the_export(caplog: pytest.LogCaptureFixture):
    doc = new_doc("Doc")
    doc.add_picture(image=data_image((1, 2, 3)))
    doc.add_picture(image=image_ref("data:image/png;base64,@@@@"))
    doc.add_picture(image=image_ref(Path("/tmp/nonexistent.png")))
    doc.add_picture(image=data_image((7, 8, 9)))
    add_text(doc, "survivor")
    with caplog.at_level(logging.WARNING, logger=PMD_LOGGER):
        text = serialize(doc)
    assert list(assets_of(text)) == ["picture-0", "picture-3"]
    assert body_of(text) == "![](asset:picture-0)\n\n![](asset:picture-3)\n\nsurvivor"
    assert assets_of(text)["picture-3"][1] == png_base64((7, 8, 9))
    assert_consistent(text)


def test_picture_crop_from_page_image():
    doc = new_doc("Doc")
    page_image = image_ref(f"data:image/png;base64,{png_base64((0, 255, 0), (40, 40))}", size=40)
    doc.add_page(page_no=1, size=Size(width=40, height=40), image=page_image)
    crop = BoundingBox(l=0, t=0, r=20, b=20, coord_origin=CoordOrigin.TOPLEFT)
    doc.add_picture(prov=provenance(1, crop))
    text = serialize(doc)
    assert body_of(text) == "![](asset:picture-0)"
    media_type, data = assets_of(text)["picture-0"]
    assert media_type == "image/png"
    with Image.open(io.BytesIO(base64.b64decode(data))) as cropped:
        assert cropped.size == (20, 20)
        assert cropped.convert("RGB").getpixel((5, 5)) == (0, 255, 0)
    assert_consistent(text)


def test_picture_crop_needs_a_page_image(caplog: pytest.LogCaptureFixture):
    doc = new_doc("Doc")
    doc.add_page(page_no=1, size=Size(width=40, height=40))
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Cropless")
    crop = BoundingBox(l=0, t=0, r=20, b=20, coord_origin=CoordOrigin.TOPLEFT)
    doc.add_picture(prov=provenance(1, crop), caption=caption)
    doc.add_picture(prov=provenance(7, crop))
    add_text(doc, "after")
    with caplog.at_level(logging.WARNING, logger=PMD_LOGGER):
        text = serialize(doc)
    assert body_of(text) == "Cropless\n\nafter"
    assert "%PMD:asset" not in text


def test_picture_crop_from_a_page_image_on_disk_is_not_read(tmp_path: Path):
    page_path = tmp_path / "page.png"
    page_path.write_bytes(make_png(size=(40, 40)))
    doc = new_doc("Doc")
    doc.add_page(page_no=1, size=Size(width=40, height=40), image=image_ref(page_path, size=40))
    doc.add_picture(prov=provenance(1, BoundingBox(l=0, t=0, r=20, b=20, coord_origin=CoordOrigin.TOPLEFT)))
    add_text(doc, "after")
    text = serialize(doc)
    assert "%PMD:asset" not in text
    assert body_of(text) == "after"


def test_pictures_inside_table_cells_and_tracks_get_assets():
    doc = new_doc("Doc")
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1))
    group = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    doc.add_picture(image=data_image(), parent=group)
    table.data = TableData(num_rows=1, num_cols=1, table_cells=[cell("x", 0, 0, header=True, ref=group)])
    track = doc.add_track(image=data_image((3, 3, 3)))
    add_text(doc, "cue", parent=track, source=TrackSource(start_time=1, end_time=2))
    text = serialize(doc)
    assert set(assets_of(text)) == {"picture-0", "track-0"}
    assert_consistent(text)


def chart_data() -> TableData:
    return TableData(
        num_rows=2,
        num_cols=2,
        table_cells=[
            cell("x", 0, 0, header=True),
            cell("y", 0, 1, header=True),
            cell("1", 1, 0),
            cell("2", 1, 1),
        ],
    )


def test_chart_data_becomes_a_table_after_the_picture():
    doc = new_doc("Doc")
    picture = doc.add_picture(image=data_image())
    picture.meta = PictureMeta(
        description=DescriptionMetaField(text="Meta desc"),
        tabular_chart=TabularChartMetaField(chart_data=chart_data(), title="Chart title"),
    )
    assert body(doc) == (
        "![Meta desc](asset:picture-0)\n\n::: table\nChart title\n\n| x | y |\n| --- | --- |\n| 1 | 2 |\n:::"
    )


def test_chart_table_can_be_disabled_and_respects_meta_filters():
    doc = new_doc("Doc")
    picture = doc.add_picture()
    picture.meta = PictureMeta(
        description=DescriptionMetaField(text="Meta desc"),
        tabular_chart=TabularChartMetaField(chart_data=chart_data()),
    )
    assert body(doc) == "Meta desc\n\n| x | y |\n| --- | --- |\n| 1 | 2 |"
    assert body(doc, enable_chart_tables=False) == "Meta desc"
    assert body(doc, blocked_meta_names={"tabular_chart"}) == "Meta desc"
    assert body(doc, blocked_meta_names={"description"}) == "| x | y |\n| --- | --- |\n| 1 | 2 |"


def test_chart_title_equal_to_caption_is_not_repeated():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Same title")
    picture = doc.add_picture(caption=caption)
    picture.meta = PictureMeta(tabular_chart=TabularChartMetaField(chart_data=chart_data(), title="Same title"))
    assert body(doc) == "Same title\n\n| x | y |\n| --- | --- |\n| 1 | 2 |"


def legacy_annotated_picture(doc: DoclingDocument):
    picture = doc.add_picture(
        annotations=[
            DescriptionAnnotation(text="A cat on a mat", provenance="test"),
            PictureTabularChartData(chart_data=chart_data(), title="Legacy chart"),
        ]
    )
    return picture


def test_legacy_annotations_are_migrated_into_meta_on_construction():
    doc = new_doc("Doc")
    picture = legacy_annotated_picture(doc)
    assert picture.meta is not None
    assert body(doc) == "A cat on a mat\n\n::: table\nLegacy chart\n\n| x | y |\n| --- | --- |\n| 1 | 2 |\n:::"


def test_legacy_annotations_without_meta_do_not_lose_the_description():
    doc = new_doc("Doc")
    picture = legacy_annotated_picture(doc)
    picture.meta = None
    markdown = MarkdownDocSerializer(doc=doc, params=MarkdownParams(image_mode=ImageRefMode.PLACEHOLDER))
    assert "A cat on a mat" in markdown.serialize().text
    assert "A cat on a mat" in body(doc)


def test_legacy_chart_annotation_without_meta_is_still_a_table():
    doc = new_doc("Doc")
    picture = legacy_annotated_picture(doc)
    picture.meta = None
    assert "| x | y |\n| --- | --- |\n| 1 | 2 |" in body(doc)


def test_legacy_classification_and_molecule_annotations_without_meta_are_a_known_loss():
    doc = new_doc("Doc")
    picture = doc.add_picture(
        annotations=[
            PictureMoleculeData(
                smi="CCO",
                confidence=0.9,
                class_name="molecule",
                segmentation=[(0.0, 0.0)],
                provenance="test",
            ),
            PictureClassificationData(
                provenance="test",
                predicted_classes=[PictureClassificationClass(class_name="bar_chart", confidence=0.9)],
            ),
        ]
    )
    picture.meta = None
    assert "CCO" not in body(doc)


def test_fillable_field_value_goes_to_the_form_section():
    doc = new_doc("Doc")
    region = doc.add_field_region()
    doc.add_field_heading(text="Personal", level=1, parent=region)
    field_form(doc, "Name:", "Ada Lovelace", region=region)
    text = serialize(doc)
    assert body_of(text) == "## Personal\n\nName: :field{name=field-2}"
    assert form_of(text) == {"field-2": "Ada Lovelace"}
    assert markers_of(text)[-2:] == ["%PMD:form", "%PMD:end"]
    assert_consistent(text)


def test_read_only_value_is_plain_text_and_has_no_form_entry():
    doc = new_doc("Doc")
    field_form(doc, "Role", "Engineer", kind="read_only")
    text = serialize(doc)
    assert body_of(text) == "Role Engineer"
    assert form_of(text) == {}
    assert "%PMD:form" not in text


def test_empty_fillable_value_is_a_field_without_entry():
    doc = new_doc("Doc")
    field_form(doc, "Empty:", "")
    field_form(doc, "Blank:", "....")
    text = serialize(doc)
    assert body_of(text) == "Empty: :field{name=field-1}\n\nBlank: :field{name=field-3}"
    assert form_of(text) == {}
    assert "%PMD:form" not in text


def test_multi_line_field_value_is_one_line_in_the_form():
    doc = new_doc("Doc")
    field_form(doc, "Notes", "line one\nline two | pipe\r\nline three")
    text = serialize(doc)
    assert form_of(text) == {"field-1": "line one line two | pipe line three"}
    assert_consistent(text)


def test_formatted_field_value_keeps_the_plain_value():
    doc = new_doc("Doc")
    region = doc.add_field_region()
    item = doc.add_field_item(parent=region)
    doc.add_field_key(text="Fmt", parent=item)
    doc.add_field_value(text="Bold val", parent=item, kind="fillable", formatting=BOLD)
    text = serialize(doc)
    assert body_of(text) == "Fmt :field{name=field-1}"
    assert form_of(text) == {"field-1": "Bold val"}


def test_field_hint_stays_in_document_order():
    doc = new_doc("Doc")
    field_form(doc, "Age", "", hint="e.g. 42")
    assert body(doc) == "Age :field{name=field-1} e.g. 42"


def test_field_value_that_looks_like_markup_is_kept_verbatim_in_the_form():
    doc = new_doc("Doc")
    field_form(doc, "Key", "**bold** [x](y) <b>")
    text = serialize(doc)
    assert form_of(text) == {"field-1": "**bold** [x](y) <b>"}
    assert_consistent(text)


def test_checkboxes_map_to_yes_and_no():
    doc = new_doc("Doc")
    doc.add_text(label=DocItemLabel.CHECKBOX_SELECTED, text="Ticked")
    doc.add_text(label=DocItemLabel.CHECKBOX_UNSELECTED, text="Not ticked")
    text = serialize(doc)
    assert body_of(text) == ":check{name=check-0} Ticked\n\n:check{name=check-1} Not ticked"
    assert form_of(text) == {"check-0": "yes", "check-1": "no"}
    assert_consistent(text)


def test_checkboxes_inside_lists():
    doc = new_doc("Doc")
    group = doc.add_list_group()
    first = doc.add_list_item(text="box item", parent=group)
    first.label = DocItemLabel.CHECKBOX_SELECTED
    second = doc.add_list_item(text="box 2", parent=group)
    second.label = DocItemLabel.CHECKBOX_UNSELECTED
    doc.add_text(label=DocItemLabel.CHECKBOX_SELECTED, text="nested box", parent=first)
    text = serialize(doc)
    assert body_of(text) == (
        "- :check{name=check-0} box item\n\n  :check{name=check-2} nested box\n\n- :check{name=check-1} box 2"
    )
    assert form_of(text) == {"check-0": "yes", "check-1": "no", "check-2": "yes"}
    assert_consistent(text)


def test_checkbox_in_a_table_cell():
    doc = new_doc("Doc")
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1))
    group = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    doc.add_text(label=DocItemLabel.CHECKBOX_SELECTED, text="agree", parent=group)
    table.data = TableData(num_rows=1, num_cols=1, table_cells=[cell("x", 0, 0, header=True, ref=group)])
    text = serialize(doc)
    assert body_of(text) == "| :check{name=check-0} agree |\n| --- |"
    assert form_of(text) == {"check-0": "yes"}
    assert_consistent(text)


def test_fillable_table_cells():
    doc = new_doc("Doc")
    add_table(
        doc,
        [
            cell("x", 0, 0, header=True),
            cell("y", 0, 1, header=True),
            cell("d", 1, 0),
            cell("", 1, 1, fillable=True),
            cell("v", 2, 0),
            cell("typed", 2, 1, fillable=True),
        ],
        3,
        2,
    )
    text = serialize(doc)
    assert body_of(text) == (
        "| x | y |\n| --- | --- |\n| d | :field{name=table-0-r1-c1} |\n| v | :field{name=table-0-r2-c1} |"
    )
    assert form_of(text) == {"table-0-r2-c1": "typed"}
    assert_consistent(text)


def test_form_entries_match_body_fields_in_a_form_document():
    doc = load_source("field_region_kv/input.json")
    text = serialize(doc)
    names = DIRECTIVE_NAME_RE.findall(body_of(text))
    entries = form_of(text)
    assert set(entries) <= {name for _, name in names}
    assert entries == {
        "field-5": "my inline value1",
        "field-7": "John Doe",
        "field-8": "Max Mustermann",
        "check-10": "no",
        "field-18": "m",
        "check-21": "no",
        "check-23": "no",
        "check-25": "no",
    }
    assert_consistent(text)


def test_legacy_key_value_graphs_are_skipped_with_a_warning(caplog: pytest.LogCaptureFixture):
    doc = load_source("kv_pre_migration.out.json")
    assert doc.key_value_items or doc.form_items
    with caplog.at_level(logging.WARNING, logger=PMD_LOGGER):
        text = serialize(doc)
    assert "no Portable Markdown form" in caplog.text
    assert_consistent(text)


def test_simple_table_is_a_pipe_table():
    doc = new_doc("Doc")
    add_table(doc, [cell("A", 0, 0, header=True), cell("B", 0, 1, header=True), cell("1", 1, 0), cell("2", 1, 1)], 2, 2)
    assert body(doc) == "| A | B |\n| --- | --- |\n| 1 | 2 |"


def test_column_span_in_the_header_uses_a_table_directive():
    doc = new_doc("Doc")
    add_table(doc, [cell("Top", 0, 0, col_span=2, header=True), cell("1", 1, 0), cell("2", 1, 1)], 2, 2)
    assert body(doc) == "::: table\n| Top | < |\n| --- | --- |\n| 1 | 2 |\n:::"


def test_row_span_in_the_body_uses_a_table_directive():
    doc = new_doc("Doc")
    add_table(
        doc,
        [
            cell("A", 0, 0, header=True),
            cell("B", 0, 1, header=True),
            cell("tall", 1, 0, row_span=2),
            cell("x", 1, 1),
            cell("y", 2, 1),
        ],
        3,
        2,
    )
    assert body(doc) == "::: table\n| A | B |\n| --- | --- |\n| tall | x |\n| ^ | y |\n:::"


def test_block_span_in_both_directions():
    doc = new_doc("Doc")
    add_table(
        doc,
        [
            cell("A", 0, 0, header=True),
            cell("B", 0, 1, header=True),
            cell("C", 0, 2, header=True),
            cell("big", 1, 0, row_span=2, col_span=2),
            cell("x", 1, 2),
            cell("y", 2, 2),
        ],
        3,
        3,
    )
    assert body(doc) == ("::: table\n| A | B | C |\n| --- | --- | --- |\n| big | < | x |\n| ^ | < | y |\n:::")


def test_several_header_rows():
    doc = new_doc("Doc")
    add_table(
        doc,
        [
            cell("H", 0, 0, row_span=2, header=True),
            cell("Group", 0, 1, header=True),
            cell("Sub", 1, 1, header=True),
            cell("a", 2, 0),
            cell("b", 2, 1),
        ],
        3,
        2,
    )
    assert body(doc) == "::: table\n| H | Group |\n| ^ | Sub |\n| --- | --- |\n| a | b |\n:::"


def test_span_crossing_the_header_boundary_is_split_there():
    doc = new_doc("Doc")
    add_table(
        doc,
        [
            cell("H", 0, 0, row_span=3, header=True),
            cell("H2", 0, 1, header=True),
            cell("H3", 1, 1, header=True),
            cell("a", 2, 1),
        ],
        3,
        2,
    )
    text = serialize(doc)
    assert body_of(text) == "::: table\n| H | H2 |\n| ^ | H3 |\n| --- | --- |\n|  | a |\n:::"
    assert_consistent(text)


def test_row_headers_become_header_columns():
    doc = new_doc("Doc")
    add_table(
        doc,
        [
            cell("A", 0, 0, header=True),
            cell("B", 0, 1, header=True),
            cell("r1", 1, 0, row_header=True),
            cell("2", 1, 1),
            cell("r2", 2, 0, row_header=True),
            cell("4", 2, 1),
        ],
        3,
        2,
    )
    assert body(doc) == "::: table {header-columns=1}\n| A | B |\n| --- | --- |\n| r1 | 2 |\n| r2 | 4 |\n:::"


def test_row_header_on_only_some_rows_is_not_a_header_column():
    doc = new_doc("Doc")
    add_table(
        doc,
        [
            cell("A", 0, 0, header=True),
            cell("B", 0, 1, header=True),
            cell("r1", 1, 0, row_header=True),
            cell("2", 1, 1),
            cell("r2", 2, 0),
            cell("4", 2, 1),
        ],
        3,
        2,
    )
    assert body(doc) == "| A | B |\n| --- | --- |\n| r1 | 2 |\n| r2 | 4 |"


def test_table_without_a_header_gets_an_empty_header_row():
    doc = new_doc("Doc")
    add_table(
        doc,
        [cell("a", 1, 0, header=True), cell("b", 1, 1, header=True), cell("c", 2, 0), cell("d", 2, 1)],
        3,
        2,
    )
    text = serialize(doc)
    assert body_of(text) == "|  |  |\n| --- | --- |\n|  |  |\n| a | b |\n| c | d |"
    assert_consistent(text)


def test_table_without_any_header_flag_uses_the_first_row_as_header():
    doc = new_doc("Doc")
    add_table(doc, [cell("a", 0, 0), cell("b", 0, 1), cell("c", 1, 0), cell("d", 1, 1)], 2, 2)
    assert body(doc) == "| a | b |\n| --- | --- |\n| c | d |"


def test_empty_tables():
    doc = new_doc("")
    add_table(doc, [], 0, 0)
    assert serialize(doc) == EMPTY_DOCUMENT
    grid = new_doc("")
    add_table(grid, [], 2, 2)
    text = serialize(grid)
    assert body_of(text) == "|  |  |\n| --- | --- |\n|  |  |"
    assert_consistent(text)


def test_cells_that_are_literally_join_marks_are_escaped():
    doc = new_doc("Doc")
    add_table(doc, [cell("<", 0, 0, header=True), cell("^", 0, 1, header=True), cell("<", 1, 0), cell("^", 1, 1)], 2, 2)
    assert body(doc) == "| \\< | \\^ |\n| --- | --- |\n| \\< | \\^ |"
    spanned = new_doc("Doc")
    add_table(
        spanned,
        [
            cell("Top", 0, 0, col_span=2, header=True),
            cell("<", 1, 0),
            cell("^", 1, 1),
        ],
        2,
        2,
    )
    assert body(spanned) == "::: table\n| Top | < |\n| --- | --- |\n| \\< | \\^ |\n:::"


def test_cells_that_look_like_delimiter_rows_are_escaped():
    doc = new_doc("Doc")
    add_table(
        doc, [cell("---", 0, 0, header=True), cell(":-:", 0, 1, header=True), cell("x", 1, 0), cell("---", 1, 1)], 2, 2
    )
    assert body(doc) == "| \\--- | \\:-: |\n| --- | --- |\n| x | --- |"


def test_pipes_in_cells_and_code_are_escaped():
    doc = new_doc("Doc")
    add_table(
        doc, [cell("a|b", 0, 0, header=True), cell("c", 0, 1, header=True), cell("x||y", 1, 0), cell("z", 1, 1)], 2, 2
    )
    assert body(doc) == "| a\\|b | c |\n| --- | --- |\n| x\\|\\|y | z |"
    inline = new_doc("Doc")
    table = inline.add_table(data=TableData(num_rows=1, num_cols=1))
    group = inline.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    inline.add_code(text="a | b", parent=group)
    table.data = TableData(num_rows=1, num_cols=1, table_cells=[cell("x", 0, 0, header=True, ref=group)])
    text = serialize(inline)
    assert body_of(text) == "| `a \\| b` |\n| --- |"
    assert_consistent(text)


def test_cell_whitespace_is_flattened_to_one_line():
    doc = new_doc("Doc")
    add_table(doc, [cell("a\nb\r\nc", 0, 0, header=True), cell("x\ufeffy", 1, 0)], 2, 1)
    assert body(doc) == "| a b c |\n| --- |\n| xy |"


def test_table_caption_and_footnote_placement():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Cap *x*")
    note = doc.add_text(label=DocItemLabel.FOOTNOTE, text="Foot_note")
    table = add_table(doc, [cell("x", 0, 0, header=True), cell("y", 1, 0)], 2, 1, caption=caption)
    table.footnotes.append(note.get_ref())
    assert body(doc) == "::: table\nCap \\*x\\*\n\n| x |\n| --- |\n| y |\n:::\n\nFoot\\_note"


def test_caption_and_footnote_made_of_inline_children():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="")
    add_runs(doc, ["Table ", ("1", BOLD), ": data"], parent=caption)
    note = doc.add_text(label=DocItemLabel.FOOTNOTE, text="")
    add_runs(doc, ["a ", ("note", ITALIC)], parent=note)
    table = add_table(doc, [cell("h", 0, 0, header=True), cell("v", 1, 0)], 2, 1, caption=caption)
    table.footnotes.append(note.get_ref())
    assert body(doc) == "::: table\nTable **1**: data\n\n| h |\n| --- |\n| v |\n:::\n\na *note*"


def test_rich_cell_with_a_list_keeps_its_text_on_one_line():
    doc = new_doc("Doc")
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1))
    group = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    items, _ = add_items(doc, ["one", "two"], parent=group)
    table.data = TableData(num_rows=1, num_cols=1, table_cells=[cell("List", 0, 0, header=True, ref=group)])
    assert items is not None
    assert body(doc) == "| one two |\n| --- |"


def test_rich_cell_with_nested_table_picture_and_field():
    doc = new_doc("Doc")
    table = doc.add_table(data=TableData(num_rows=2, num_cols=2))
    lists = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    add_items(doc, ["one", "two"], parent=lists)
    nested = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    add_table(doc, [cell("ih", 0, 0, header=True), cell("iv", 1, 0)], 2, 1, parent=nested)
    pictures = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    doc.add_picture(image=data_image(), parent=pictures)
    fields = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    add_text(doc, "name:", parent=fields)
    doc.add_field_value(text="Ada", parent=fields, kind="fillable")
    table.data = TableData(
        num_rows=2,
        num_cols=2,
        table_cells=[
            cell("List", 0, 0, header=True, ref=lists),
            cell("Nested", 0, 1, header=True, ref=nested),
            cell("Pic", 1, 0, ref=pictures),
            cell("Field", 1, 1, ref=fields),
        ],
    )
    text = serialize(doc)
    assert body_of(text) == (
        "| one two | ih iv |\n| --- | --- |\n| ![](asset:picture-0) | name: :field{name=field-3} |"
    )
    assert form_of(text) == {"field-3": "Ada"}
    assert_consistent(text)


def test_deeply_nested_tables_are_flattened():
    doc = new_doc("Doc")
    current = doc.add_table(data=TableData(num_rows=1, num_cols=1))
    for index in range(40):
        group = doc.add_group(parent=current, label=GroupLabel.UNSPECIFIED)
        inner = doc.add_table(data=TableData(num_rows=1, num_cols=1), parent=group)
        current.data = TableData(num_rows=1, num_cols=1, table_cells=[cell(f"t{index}", 0, 0, header=True, ref=group)])
        current = inner
    current.data = TableData(num_rows=1, num_cols=1, table_cells=[cell("leaf", 0, 0, header=True)])
    text = serialize(doc)
    assert body_of(text) == "| leaf |\n| --- |"
    assert_consistent(text)


def test_large_table_keeps_its_shape():
    rows, cols = 120, 12
    cells = [cell(f"{r}x{c}", r, c, header=r == 0) for r in range(rows) for c in range(cols)]
    doc = new_doc("Doc")
    add_table(doc, cells, rows, cols)
    lines = body(doc).split("\n")
    assert len(lines) == rows + 1
    assert lines[0] == "| " + " | ".join(f"0x{c}" for c in range(cols)) + " |"
    assert lines[-1].endswith("| 119x11 |")


def test_ordered_list_keeps_its_start_number():
    doc = new_doc("Doc")
    add_items(doc, [("a", "7."), ("b", "8."), ("c", "9.")], enumerated=True)
    assert body(doc) == "7. a\n8. b\n9. c"


def test_ordered_list_without_markers_is_numbered_from_one():
    doc = new_doc("Doc")
    add_items(doc, ["a", "b"], enumerated=True)
    assert body(doc) == "1. a\n2. b"


@pytest.mark.parametrize(
    ("items", "enumerated", "expected"),
    [
        ([("a", "•"), ("b", "*")], False, "- a\n- b"),
        ([("a", "(iv)"), ("b", "(v)")], True, "- (iv) a\n- (v) b"),
        ([("a", "A."), ("b", "B)")], True, "- A. a\n- B) b"),
        ([("a", "1)"), ("b", "2)")], True, "1. a\n2. b"),
        ([("a", "-"), ("b", "")], False, "- a\n- b"),
    ],
    ids=["bullets", "roman", "alpha", "paren-numbers", "dash"],
)
def test_odd_list_markers(items, enumerated, expected):
    doc = new_doc("Doc")
    add_items(doc, items, enumerated=enumerated)
    assert body(doc) == expected


def test_nested_ordered_and_bulleted_lists():
    doc = new_doc("Doc")
    _, items = add_items(doc, ["a", "b"])
    _, inner = add_items(doc, ["x", "y"], parent=items[0], enumerated=True)
    add_items(doc, ["deep"], parent=inner[1])
    text = serialize(doc)
    assert body_of(text) == "- a\n\n  1. x\n\n  2. y\n\n     - deep\n\n- b"
    assert_consistent(text)


def test_code_table_and_picture_inside_list_items():
    doc = new_doc("Doc")
    _, items = add_items(doc, ["first", "second", "third"])
    doc.add_code(text="print(1)\nprint(2)", parent=items[0], code_language=CodeLanguageLabel.PYTHON)
    add_table(doc, [cell("h1", 0, 0, header=True), cell("h2", 0, 1, header=True)], 1, 2, parent=items[1])
    doc.add_picture(image=data_image(), parent=items[2])
    text = serialize(doc)
    assert body_of(text) == (
        "- first\n\n  ```python\n  print(1)\n  print(2)\n  ```\n\n"
        "- second\n\n  | h1 | h2 |\n  | --- | --- |\n\n"
        "- third\n\n  ![](asset:picture-0)"
    )
    assert_consistent(text)


def test_paragraph_child_of_a_list_item_is_indented_by_the_marker_width():
    doc = new_doc("Doc")
    _, items = add_items(doc, ["a", "b"], enumerated=True)
    add_text(doc, "continued", parent=items[0])
    assert body(doc) == "1. a\n\n   continued\n\n2. b"


def test_orphan_sub_list_gets_an_empty_item():
    doc = new_doc("Doc")
    group = doc.add_list_group()
    sub = doc.add_list_group(parent=group)
    doc.add_list_item(text="orphan", parent=sub)
    text = serialize(doc)
    assert body_of(text) == "- - orphan"
    assert_consistent(text)


def test_empty_list_items():
    doc = new_doc("Doc")
    add_items(doc, ["a", ""])
    text = serialize(doc)
    assert body_of(text) == "- a\n\n-"
    assert_consistent(text)


def test_forty_levels_of_lists_stay_within_the_nesting_limit():
    doc = new_doc("Doc")
    parent = None
    for level in range(40):
        group = doc.add_list_group(parent=parent)
        parent = doc.add_list_item(text=f"L{level}", parent=group)
    text = serialize(doc)
    lines = body_of(text).split("\n")
    for level in range(31):
        assert f"{'  ' * level}- L{level}" in lines
    for level in range(31, 40):
        assert f"{'  ' * 31}L{level}" in lines
    assert max(len(line) - len(line.lstrip()) for line in lines) <= 2 * 32
    assert_consistent(text)


def test_page_breaks_inside_a_list_are_opt_in():
    doc = new_doc("Doc")
    for page_no in (1, 2, 3):
        doc.add_page(page_no=page_no, size=Size(width=1, height=1))
    group = doc.add_list_group()
    for text, page_no in (("a", 1), ("b", 2), ("c", 2), ("d", 3)):
        doc.add_list_item(text=text, parent=group, prov=provenance(page_no))
    add_text(doc, "after", prov=provenance(3))
    assert body(doc) == "- a\n- b\n- c\n- d\n\nafter"
    with_breaks = serialize(doc, include_page_breaks=True)
    assert body_of(with_breaks) == "- a\n\n:: page-break\n\n- b\n- c\n\n:: page-break\n\n- d\n\nafter"
    assert_consistent(with_breaks)


def test_page_breaks_between_paragraphs():
    doc = new_doc("Doc")
    doc.add_page(page_no=1, size=Size(width=1, height=1))
    doc.add_page(page_no=2, size=Size(width=1, height=1))
    add_text(doc, "one", prov=provenance(1))
    add_text(doc, "two", prov=provenance(2))
    assert body(doc, include_page_breaks=True) == "one\n\n:: page-break\n\ntwo"


def test_adjacent_lists_of_the_same_kind_merge():
    doc = new_doc("Doc")
    add_items(doc, ["a"])
    add_items(doc, ["b"])
    assert body(doc) == "- a\n\n- b"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "x = 1\n```\n%PMD:end\n\\%PMD:meta\n  %PMD:body\nprint('a|b')\n````",
            "`````python\nx = 1\n```\n\\%PMD:end\n\\\\%PMD:meta\n  %PMD:body\nprint('a|b')\n````\n`````",
        ),
        ("plain", "```python\nplain\n```"),
        ("a\r\nb\rc", "```python\na\nb\nc\n```"),
        ("tab\there", "```python\ntab\there\n```"),
        ("```", "````python\n```\n````"),
        ("~~~\n$ echo", "```python\n~~~\n$ echo\n```"),
    ],
    ids=["fences-and-markers", "plain", "line-endings", "tabs", "only-fence", "tilde"],
)
def test_code_blocks(text: str, expected: str):
    doc = new_doc("Doc")
    doc.add_code(text=text, code_language=CodeLanguageLabel.PYTHON)
    out = serialize(doc)
    assert body_of(out) == expected
    assert_consistent(out)


def test_code_without_language_has_a_bare_fence_and_empty_code_is_dropped():
    doc = new_doc("Doc")
    doc.add_code(text="plain")
    doc.add_code(text="")
    assert body(doc) == "```\nplain\n```"


def test_code_block_never_forms_a_section_marker():
    doc = new_doc("Doc")
    doc.add_code(text="%PMD:end\n%PMD:body\n\\%PMD:x\n\\\\%PMD:y", code_language=CodeLanguageLabel.BASH)
    text = serialize(doc)
    lines = text.split("\n")
    assert [line for line in lines if line.startswith("%PMD")] == [
        "%PMD-0.1",
        "%PMD:meta",
        "%PMD:body",
        "%PMD:end",
    ]
    assert "\\%PMD:end" in lines
    assert "\\\\%PMD:x" in lines
    assert "\\\\\\%PMD:y" in lines


def test_formula_is_a_latex_code_block():
    doc = new_doc("Doc")
    doc.add_formula(text="E = mc^2")
    assert body(doc) == "```latex\nE = mc^2\n```"


def test_undecoded_formula_keeps_its_original_text():
    doc = new_doc("Doc")
    doc.add_formula(text="", orig="\\alpha_1")
    text = serialize(doc)
    assert body_of(text) == "\\\\alpha\\_1"
    assert_consistent(text)


def test_formula_and_code_inside_a_line_are_code_spans():
    doc = new_doc("Doc")
    group = doc.add_inline_group()
    add_text(doc, "where ", parent=group)
    doc.add_formula(text="x_1", parent=group)
    add_text(doc, " holds, call ", parent=group)
    doc.add_code(text="f(`x`)", parent=group)
    assert body(doc) == "where `x_1` holds, call ``f(`x`)``"


def test_track_has_caption_cover_and_cues():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Episode *1*")
    track = doc.add_track(image=data_image(), caption=caption)
    add_text(doc, "Hello", parent=track, source=TrackSource(start_time=1, end_time=2, voice="A"), formatting=BOLD)
    add_text(doc, "World # x", parent=track, source=TrackSource(start_time=2, end_time=3))
    text = serialize(doc)
    assert body_of(text) == "Episode \\*1\\*\n\n![Episode \\*1\\*](asset:track-0)\n\n**Hello**\n\nWorld # x"
    assert set(assets_of(text)) == {"track-0"}
    assert_consistent(text)


def test_track_without_cover_or_caption_is_just_its_cues():
    doc = new_doc("Doc")
    track = doc.add_track()
    add_text(doc, "first", parent=track, source=TrackSource(start_time=None, end_time=None, voice="user"))
    add_text(doc, "second", parent=track, source=TrackSource(start_time=1, end_time=2))
    assert body(doc) == "first\n\nsecond"


def test_track_cover_that_cannot_be_read_is_left_out():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Cap")
    track = doc.add_track(image=image_ref(AnyUrl("https://example.org/c.png")), caption=caption)
    add_text(doc, "cue", parent=track, source=TrackSource(start_time=1, end_time=2))
    text = serialize(doc)
    assert body_of(text) == "Cap\n\ncue"
    assert "%PMD:asset" not in text


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        (["(", ("bold", BOLD), ")x"], "(**bold**)x"),
        (["a", ("(b)", BOLD), "c"], "a(b)c"),
        (["a", ('"q"', BOLD), "z"], 'a"q"z'),
        ([("one", BOLD), ("two", ITALIC), ("three", BOLD_ITALIC)], "**one***two****three***"),
        (["a ", (" b ", BOLD), " c"], "a  **b**  c"),
        ([("a", ITALIC), ("b", ITALIC)], "*ab*"),
        ([("a", BOLD), (" ", None), ("b", BOLD)], "**a** **b**"),
        ([("snake_case", ITALIC)], "*snake\\_case*"),
        ([("**", BOLD)], "**\\*\\***"),
        ([("x", BOLD), (".", None)], "**x**."),
    ],
    ids=[
        "punctuation-outside",
        "punctuation-inside-loses-emphasis",
        "quotes-lose-emphasis",
        "adjacent-runs",
        "edge-whitespace-hoisted",
        "merged-runs",
        "bold-separated-by-space",
        "underscore-in-italic",
        "bold-asterisks-only",
        "bold-then-punctuation",
    ],
)
def test_emphasis(runs, expected):
    doc = new_doc("Doc")
    add_runs(doc, runs)
    text = serialize(doc)
    assert body_of(text) == expected
    assert_consistent(text)


def test_formatting_can_be_turned_off():
    doc = new_doc("Doc")
    add_text(doc, "bold link", formatting=BOLD, hyperlink=AnyUrl("https://x.org"))
    assert body(doc) == "[**bold link**](https://x.org/)"
    assert body(doc, include_formatting=False) == "[bold link](https://x.org/)"
    assert body(doc, include_hyperlinks=False) == "**bold link**"
    assert body(doc, include_formatting=False, include_hyperlinks=False) == "bold link"


def test_whole_item_formatting_hoists_edge_whitespace():
    doc = new_doc("Doc")
    add_text(doc, "  bold ", formatting=BOLD)
    assert body(doc) == "**bold**"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("# not heading", "\\# not heading"),
        ("#", "\\#"),
        ("#hashtag", "#hashtag"),
        ("> quote", "\\> quote"),
        ("- dash", "\\- dash"),
        ("+ plus", "\\+ plus"),
        ("1. one", "1\\. one"),
        ("2) two", "2\\) two"),
        ("1986. A great year", "1986\\. A great year"),
        ("12345678901. big", "12345678901. big"),
        ("| pipe |", "\\| pipe |"),
        ("::: dir", "\\::: dir"),
        ("%PMD:end", "\\%PMD:end"),
        ("\\%PMD:x", "\\\\%PMD:x"),
        ("~~~ tilde", "\\~~~ tilde"),
        ("```", "\\`\\`\\`"),
        ("=== eq", "=== eq"),
        ("===", "\\==="),
        ("---", "\\---"),
        ("***", "\\*\\*\\*"),
        ("___", "\\_\\_\\_"),
        ("a_b_c", "a\\_b\\_c"),
        ("*star* and _und_", "\\*star\\* and \\_und\\_"),
        ("<b>x</b>", "\\<b>x\\</b>"),
        ("&amp; &copy; & &#169; &#xA9;", "\\&amp; \\&copy; & \\&#169; \\&#xA9;"),
        ("a:b :span[x]{lang=fr}", "a:b :span\\[x\\]\\{lang=fr}"),
        ("{braces}", "\\{braces}"),
        ("[link](x)", "\\[link\\](x)"),
        ("![i](asset:x)", "!\\[i\\](asset:x)"),
        ("`tick`", "\\`tick\\`"),
        ("a\\b", "a\\\\b"),
        ("10:30[a]", "10:30\\[a\\]"),
        ("Setext\n---", "Setext\\\n\\---"),
        ("a\n===", "a\\\n\\==="),
        ("line1\nline2\n\nline3", "line1\\\nline2\n\nline3"),
        ("trailing  \nhard", "trailing\\\nhard"),
        ("  indented", "indented"),
        ("    code", "code"),
        ("1. a\n2) b\n- c\n# d", "1\\. a\\\n2\\) b\\\n\\- c\\\n\\# d"),
    ],
)
def test_text_escaping(text: str, expected: str):
    doc = new_doc("Doc")
    add_text(doc, text)
    out = serialize(doc)
    assert body_of(out) == expected
    assert_consistent(out)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a\r\nb\rc", "a\\\nb\\\nc"),
        ("\ufeffbom", "bom"),
        ("mid\ufeffdle", "middle"),
        ("tab\tbed", "tab\tbed"),
        ("x\u00a0y", "x\u00a0y"),
        ("x\u2028y", "x\u2028y"),
    ],
    ids=["line-endings", "leading-bom", "inner-bom", "tab", "nbsp", "line-separator"],
)
def test_special_whitespace_in_paragraphs(text: str, expected: str):
    doc = new_doc("Doc")
    add_text(doc, text)
    out = serialize(doc)
    assert body_of(out) == expected
    assert "\r" not in out
    assert "\ufeff" not in out
    assert_consistent(out)


def test_special_whitespace_in_titles_headings_and_meta():
    doc = new_doc("Doc")
    doc.add_title(text="\ufeffTitle\r\nwith\tbreaks")
    doc.add_heading(text="Head\r\nline", level=1)
    out = serialize(doc)
    assert section_lines(out, "%PMD:meta") == ["title: Title with breaks"]
    assert body_of(out) == "# Title with\tbreaks {.title}\n\n## Head line"
    assert_consistent(out)


def test_headings():
    doc = new_doc("Doc")
    doc.add_title(text="Main")
    doc.add_heading(text="One", level=1)
    doc.add_heading(text="Two", level=2)
    doc.add_heading(text="Five", level=5)
    doc.add_heading(text="Deep", level=9)
    doc.add_heading(text="  ", level=1)
    assert body(doc) == "# Main {.title}\n\n## One\n\n### Two\n\n###### Five\n\n###### Deep"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Closing #", "## Closing \\#"),
        ("Closing ###", "## Closing \\###"),
        ("# Hash", "## # Hash"),
        ("Brace {.x}", "## Brace \\{.x}"),
        ("Multi\nline", "## Multi line"),
        ("Setext\n===", "## Setext ==="),
    ],
)
def test_heading_text_cannot_close_or_extend_the_heading(text: str, expected: str):
    doc = new_doc("Doc")
    doc.add_heading(text=text, level=1)
    out = serialize(doc)
    assert body_of(out) == expected
    assert_consistent(out)


def test_heading_with_inline_children_and_formatting():
    doc = new_doc("Doc")
    heading = doc.add_heading(text="", level=1)
    add_runs(doc, ["Plain ", ("bold", BOLD)], parent=heading)
    assert body(doc) == "## Plain **bold**"


def test_field_heading_levels():
    doc = new_doc("Doc")
    region = doc.add_field_region()
    doc.add_field_heading(text="Level one", level=1, parent=region)
    doc.add_field_heading(text="Level three", level=3, parent=region)
    assert body(doc) == "## Level one\n\n#### Level three"


@pytest.mark.parametrize(
    ("hyperlink", "expected"),
    [
        (AnyUrl("https://example.org/a?b=1&c=2"), "[here](https://example.org/a?b=1&c=2)"),
        (AnyUrl("https://x.org/#a"), "[here](https://x.org/#a)"),
        (AnyUrl("https://x.org/?a=b&amp;c=d"), "[here](https://x.org/?a=b\\&amp;c=d)"),
        (AnyUrl("https://x.org/a_(b)"), "[here](https://x.org/a_%28b%29)"),
        (AnyUrl("https://x.org/a%20b"), "[here](https://x.org/a%20b)"),
        (AnyUrl("mailto:a@b.org"), "[here](mailto:a@b.org)"),
        (Path("docs/a.md"), "here"),
        (Path("#section"), "here"),
        (Path("/tmp/x.pdf"), "here"),
        (AnyUrl("javascript:alert(1)"), "here"),
        (AnyUrl("data:text/html;base64,PGI+"), "here"),
    ],
    ids=[
        "web",
        "fragment-on-web-url",
        "entity-like-ampersand",
        "parentheses",
        "encoded-space",
        "mailto",
        "relative",
        "anchor-without-target",
        "absolute-path",
        "javascript",
        "data",
    ],
)
def test_links(hyperlink, expected):
    doc = new_doc("Doc")
    add_text(doc, "here", hyperlink=hyperlink)
    out = serialize(doc)
    assert body_of(out) == expected
    assert_consistent(out)


def test_unsafe_link_scheme_logs_a_warning(caplog: pytest.LogCaptureFixture):
    doc = new_doc("Doc")
    add_text(doc, "click", hyperlink=AnyUrl("javascript:alert(1)"))
    with caplog.at_level(logging.WARNING, logger=PMD_LOGGER):
        assert body(doc) == "click"
    assert "unsafe scheme" in caplog.text


def test_link_text_with_markup_characters_is_escaped():
    doc = new_doc("Doc")
    add_runs(doc, [("a [b] *c*", None, AnyUrl("https://x.org")), " tail"])
    assert body(doc) == "[a \\[b\\] \\*c\\*](https://x.org/) tail"


def test_adjacent_links_stay_separate_links():
    doc = new_doc("Doc")
    add_runs(doc, [("one", None, AnyUrl("https://a.org")), ("two", None, AnyUrl("https://b.org"))])
    assert body(doc) == "[one](https://a.org/)[two](https://b.org/)"


def test_language_on_a_heading_is_an_attribute():
    doc = new_doc("Doc")
    heading = doc.add_heading(text="Bonjour", level=1)
    heading.meta = BaseMeta(language=language("fr"))
    title = doc.add_title(text="Titel")
    title.meta = BaseMeta(language=language("de"))
    assert body(doc) == "## Bonjour {lang=fr}\n\n# Titel {.title lang=de}"


def test_language_on_a_paragraph_wraps_it_in_a_span():
    doc = new_doc("Doc")
    doc.body.meta = BaseMeta(language=language("en"))
    paragraph = add_text(doc, "Hallo Welt")
    paragraph.meta = BaseMeta(language=language("de"))
    add_text(doc, "English again")
    out = serialize(doc)
    assert body_of(out) == ":span[Hallo Welt]{lang=de}\n\nEnglish again"
    assert_consistent(out)


def test_language_on_an_inline_run():
    doc = new_doc("Doc")
    group = doc.add_inline_group()
    add_text(doc, "the word ", parent=group)
    word = add_text(doc, "liberté", parent=group)
    word.meta = BaseMeta(language=language("fr"))
    add_text(doc, " here", parent=group)
    assert body(doc) == "the word :span[liberté]{lang=fr} here"


def test_language_on_a_list_and_a_table():
    doc = new_doc("Doc")
    group, _ = add_items(doc, ["uno", "dos"])
    group.meta = BaseMeta(language=language("es"))
    table = add_table(doc, [cell("hola", 0, 0, header=True)], 1, 1)
    table.meta = BaseMeta(language=language("es"))
    out = serialize(doc)
    assert body_of(out) == "::: block {lang=es}\n- uno\n- dos\n:::\n\n::: table {lang=es}\n| hola |\n| --- |\n:::"
    assert_consistent(out)


def test_language_on_code_and_picture():
    doc = new_doc("Doc")
    code = doc.add_code(text="x = 1", code_language=CodeLanguageLabel.PYTHON)
    code.meta = BaseMeta(language=language("en"))
    picture = doc.add_picture(image=data_image())
    picture.meta = PictureMeta(language=language("fr"))
    out = serialize(doc)
    assert body_of(out) == (
        "::: block {lang=en}\n```python\nx = 1\n```\n:::\n\n::: figure {lang=fr}\n![](asset:picture-0)\n:::"
    )
    assert_consistent(out)


def test_inherited_language_is_not_repeated():
    doc = new_doc("Doc")
    group, items = add_items(doc, ["uno", "dos"])
    group.meta = BaseMeta(language=language("es"))
    items[0].meta = BaseMeta(language=language("es"))
    items[1].meta = BaseMeta(language=language("it"))
    out = serialize(doc)
    assert body_of(out) == "::: block {lang=es}\n- uno\n- :span[dos]{lang=it}\n:::"
    assert_consistent(out)


def test_language_blocked_by_meta_filter_is_not_written():
    doc = new_doc("Doc")
    heading = doc.add_heading(text="Bonjour", level=1)
    heading.meta = BaseMeta(language=language("fr"))
    assert body(doc, blocked_meta_names={"language"}) == "## Bonjour"


def test_inline_directive_and_attribute_syntax_in_text_is_escaped():
    doc = new_doc("Doc")
    add_text(doc, ":span[x]{lang=fr} :field{name=a} :check{name=b}")
    out = serialize(doc)
    assert body_of(out) == ":span\\[x\\]\\{lang=fr} :field\\{name=a} :check\\{name=b}"
    assert form_of(out) == {}
    assert_consistent(out)


def test_text_cannot_inject_sections_or_assets():
    doc = new_doc("Doc")
    add_text(doc, "x\n%PMD:asset evil image/png base64\nAAAA\n%PMD:end\nmore")
    add_text(doc, "![x](asset:evil)")
    out = serialize(doc)
    assert markers_of(out) == ["%PMD-0.1", "%PMD:meta", "%PMD:body", "%PMD:end"]
    assert_consistent(out)


def test_meta_values_cannot_inject_sections():
    doc = new_doc("Doc\n%PMD:end")
    doc.body.meta = BaseMeta(
        summary=SummaryMetaField(text="a\n%PMD:body\nb"),
        keywords=KeywordsMetaField(values=["k\n%PMD:end", "   ", ""]),
    )
    add_text(doc, "x")
    out = serialize(doc)
    assert markers_of(out) == ["%PMD-0.1", "%PMD:meta", "%PMD:body", "%PMD:end"]
    assert all(not line.startswith("%PMD") for line in section_lines(out, "%PMD:meta"))
    assert_consistent(out)


def test_form_values_cannot_inject_sections():
    doc = new_doc("Doc")
    field_form(doc, "Key", "a\n%PMD:end\nb")
    out = serialize(doc)
    assert markers_of(out) == ["%PMD-0.1", "%PMD:meta", "%PMD:body", "%PMD:form", "%PMD:end"]
    assert form_of(out) == {"field-1": "a %PMD:end b"}


def test_caption_with_section_marker_text_is_escaped():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="%PMD:end")
    doc.add_picture(image=data_image(), caption=caption)
    out = serialize(doc)
    assert markers_of(out) == ["%PMD-0.1", "%PMD:meta", "%PMD:body", "%PMD:asset", "%PMD:end"]
    assert_consistent(out)


def test_quote_like_and_rule_like_cells_and_captions_are_safe():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="> quoted\n- item")
    add_table(doc, [cell("# h", 0, 0, header=True), cell("> q", 1, 0)], 2, 1, caption=caption)
    out = serialize(doc)
    assert body_of(out) == "::: table\n\\> quoted\\\n\\- item\n\n| # h |\n| --- |\n| > q |\n:::"
    assert_consistent(out)


def test_markdown_comparison_text_content_is_complete():
    doc = load_source("activities.json")
    pmd = serialize(doc)
    markdown = (
        MarkdownDocSerializer(doc=doc, params=MarkdownParams(image_mode=ImageRefMode.PLACEHOLDER)).serialize().text
    )
    pmd_words = set(re.findall(r"[A-Za-z]{5,}", pmd))
    markdown_words = set(re.findall(r"[A-Za-z]{5,}", re.sub(r"<!--.*?-->", "", markdown)))
    missing = markdown_words - pmd_words
    assert not missing, sorted(missing)[:20]


def test_large_export_is_not_slower_than_a_small_multiple_of_markdown():
    doc = load_source("2408.09869v3_enriched.json")
    start = time.perf_counter()
    text = serialize(doc)
    pmd_seconds = time.perf_counter() - start
    start = time.perf_counter()
    MarkdownDocSerializer(doc=doc, params=MarkdownParams(image_mode=ImageRefMode.EMBEDDED)).serialize()
    markdown_seconds = time.perf_counter() - start
    assert_consistent(text)
    assert pmd_seconds < max(10 * markdown_seconds, 2.0)


def test_many_inline_runs_and_long_paragraphs_are_linear_enough():
    doc = new_doc("Doc")
    group = doc.add_inline_group()
    for index in range(6000):
        add_text(doc, f"w{index} ", parent=group, formatting=BOLD if index % 2 == 0 else None)
    start = time.perf_counter()
    out = serialize(doc)
    assert time.perf_counter() - start < 10
    assert out.count("**") == 6000
    long = new_doc("Doc")
    add_text(long, "word *x* _y_ [z] " * 50000)
    start = time.perf_counter()
    assert_consistent(serialize(long))
    assert time.perf_counter() - start < 10


def test_big_list_is_serialized_without_blowing_up():
    doc = new_doc("Doc")
    group = doc.add_list_group()
    for index in range(5000):
        doc.add_list_item(text=f"item {index}", parent=group)
    lines = body(doc).split("\n")
    assert len(lines) == 5000
    assert lines[0] == "- item 0"
    assert lines[-1] == "- item 4999"


def test_deeply_nested_groups_of_moderate_depth_do_not_overflow():
    doc = new_doc("Doc")
    parent = None
    for _ in range(100):
        parent = doc.add_group(parent=parent, label=GroupLabel.UNSPECIFIED)
    add_text(doc, "leaf", parent=parent)
    assert body(doc) == "leaf"


def test_per_call_overrides_do_not_leak_into_later_calls():
    doc = new_doc("Doc")
    doc.add_page(page_no=1, size=Size(width=1, height=1))
    doc.add_page(page_no=2, size=Size(width=1, height=1))
    add_text(doc, "one", prov=provenance(1))
    doc.add_picture(image=data_image(), prov=provenance(2))
    doc.add_text(label=DocItemLabel.CHECKBOX_SELECTED, text="c", prov=provenance(2))
    serializer = PmdDocSerializer(doc=doc)
    full = serializer.serialize().text
    first = serializer.serialize(pages={1}).text
    second = serializer.serialize(pages={2}).text
    placeholder = serializer.serialize(image_mode=ImageRefMode.PLACEHOLDER).text
    assert serializer.serialize().text == full
    assert body_of(first) == "one"
    assert assets_of(first) == {} and form_of(first) == {}
    assert set(assets_of(second)) == {"picture-0"} and form_of(second) == {"check-1": "yes"}
    assert assets_of(placeholder) == {}
    assert set(assets_of(full)) == {"picture-0"}


@pytest.mark.parametrize(
    "uri",
    [
        "data:image/png%0A%25PMD:end;base64,AAAA",
        "data:image/png%20x;base64,AAAA",
        "data:image/p;ng;base64,AAAA",
    ],
)
def test_media_type_cannot_inject_into_the_asset_header(uri: str):
    doc = new_doc("Doc")
    doc.add_picture(image=image_ref(uri))
    text = serialize(doc)
    assert markers_of(text) == [
        "%PMD-0.1",
        "%PMD:meta",
        "%PMD:body",
        *(["%PMD:asset"] * len(assets_of(text))),
        "%PMD:end",
    ]
    assert_consistent(text)


def test_embedded_image_media_type_other_than_png_is_kept():
    doc = new_doc("Doc")
    jpeg = io.BytesIO()
    Image.new("RGB", (4, 4), (1, 2, 3)).save(jpeg, "JPEG")
    payload = base64.b64encode(jpeg.getvalue()).decode()
    doc.add_picture(image=image_ref(f"data:image/jpeg;base64,{payload}", mimetype="image/jpeg"))
    assert assets_of(serialize(doc)) == {"picture-0": ("image/jpeg", payload)}


def described(text: str, code: str | None = None) -> FloatingMeta:
    return FloatingMeta(description=DescriptionMetaField(text=text), language=language(code) if code else None)


def two_row_table(doc: DoclingDocument, **kwargs):
    return add_table(doc, [cell("h", 0, 0, header=True), cell("v", 1, 0)], 2, 1, **kwargs)


def test_table_description_follows_the_table_before_footnotes():
    doc = new_doc("Doc")
    note = doc.add_text(label=DocItemLabel.FOOTNOTE, text="fn")
    table = two_row_table(doc)
    table.meta = described("Table desc")
    table.footnotes.append(note.get_ref())
    assert body(doc) == "| h |\n| --- |\n| v |\n\nTable desc\n\nfn"


def test_table_description_stays_outside_the_directive_and_carries_its_language():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Cap")
    table = two_row_table(doc, caption=caption)
    table.meta = described("Table desc", "fr")
    out = serialize(doc)
    assert body_of(out) == "::: table {lang=fr}\nCap\n\n| h |\n| --- |\n| v |\n:::\n\n:span[Table desc]{lang=fr}"
    assert_consistent(out)


def test_code_block_description_follows_code_and_caption():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="CodeCap")
    code = doc.add_code(text="x=1", code_language=CodeLanguageLabel.PYTHON, caption=caption)
    code.meta = described("Code desc")
    plain = new_doc("Doc")
    other = plain.add_code(text="x=1", code_language=CodeLanguageLabel.PYTHON)
    other.meta = described("Code desc")
    assert body(doc) == "```python\nx=1\n```\n\nCodeCap\n\nCode desc"
    assert body(plain) == "```python\nx=1\n```\n\nCode desc"


def test_inline_code_description_stays_on_the_line():
    doc = new_doc("Doc")
    group = doc.add_inline_group()
    add_text(doc, "call ", parent=group)
    code = doc.add_code(text="f()", parent=group)
    code.meta = described("Code desc")
    assert body(doc) == "call `f()` Code desc"


def test_code_description_with_a_differing_language_is_wrapped_with_the_block():
    doc = new_doc("Doc")
    code = doc.add_code(text="x=1")
    code.meta = described("Beschreibung", "de")
    out = serialize(doc)
    assert body_of(out) == "::: block {lang=de}\n```\nx=1\n```\n:::\n\n:span[Beschreibung]{lang=de}"
    assert_consistent(out)


def test_picture_description_with_a_differing_language_is_alt_text_in_a_figure():
    doc = new_doc("Doc")
    picture = doc.add_picture(image=data_image())
    picture.meta = PictureMeta(description=DescriptionMetaField(text="Beschreibung"), language=language("de"))
    out = serialize(doc)
    assert body_of(out) == "::: figure {lang=de}\n![Beschreibung](asset:picture-0)\n:::"
    assert_consistent(out)


def test_track_with_a_readable_cover_uses_the_description_as_alt_text():
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Cap")
    track = doc.add_track(image=data_image(), caption=caption)
    track.meta = described("Track desc")
    add_text(doc, "cue", parent=track, source=TrackSource(start_time=1, end_time=2))
    out = serialize(doc)
    assert body_of(out) == "Cap\n\n![Track desc](asset:track-0)\n\ncue"
    assert_consistent(out)


@pytest.mark.parametrize(
    "image",
    [None, image_ref(AnyUrl("https://example.org/c.png"))],
    ids=["no-cover", "unreadable-cover"],
)
def test_track_without_a_readable_cover_gets_the_description_as_a_paragraph(image):
    doc = new_doc("Doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Cap")
    track = doc.add_track(image=image, caption=caption)
    track.meta = described("Track desc")
    add_text(doc, "cue", parent=track, source=TrackSource(start_time=1, end_time=2))
    out = serialize(doc)
    assert body_of(out) == "Cap\n\nTrack desc\n\ncue"
    assert "%PMD:asset" not in out


@pytest.mark.parametrize("kind", ["key_values", "form"])
def test_legacy_graph_is_skipped_but_its_description_is_written(kind: str):
    doc = new_doc("Doc")
    graph = GraphData(cells=[], links=[])
    item = doc.add_key_values(graph=graph) if kind == "key_values" else doc.add_form(graph=graph)
    item.meta = described("Graph desc")
    assert body(doc) == "Graph desc"


@pytest.mark.parametrize("kind", ["key_values", "form"])
@pytest.mark.parametrize("with_caption", [True, False], ids=["caption", "footnote"])
def test_legacy_graph_keeps_its_caption_and_footnotes(kind: str, with_caption: bool):
    doc = new_doc("Doc")
    graph = GraphData(cells=[], links=[])
    item = doc.add_key_values(graph=graph) if kind == "key_values" else doc.add_form(graph=graph)
    item.meta = described("Graph desc")
    if with_caption:
        item.captions.append(doc.add_text(label=DocItemLabel.CAPTION, text="Cap").get_ref())
        expected = "Cap\n\nGraph desc"
    else:
        item.footnotes.append(doc.add_text(label=DocItemLabel.FOOTNOTE, text="Note").get_ref())
        expected = "Graph desc\n\nNote"
    assert body(doc) == expected


def test_meta_description_is_preferred_over_the_legacy_one():
    doc = new_doc("Doc")
    picture = doc.add_picture(annotations=[DescriptionAnnotation(text="legacy desc", provenance="test")])
    picture.meta = PictureMeta(description=DescriptionMetaField(text="meta desc"))
    assert body(doc) == "meta desc"
    legacy = new_doc("Doc")
    only_legacy = legacy.add_picture(annotations=[DescriptionAnnotation(text="legacy desc", provenance="test")])
    only_legacy.meta = None
    assert body(legacy) == "legacy desc"


def test_legacy_table_description_is_written_after_the_table():
    doc = new_doc("Doc")
    table = two_row_table(doc, annotations=[DescriptionAnnotation(text="tbl legacy", provenance="test")])
    table.meta = None
    assert body(doc) == "| h |\n| --- |\n| v |\n\ntbl legacy"


def test_blocked_or_unallowed_meta_names_hide_every_description():
    doc = new_doc("Doc")
    legacy = doc.add_picture(annotations=[DescriptionAnnotation(text="legacy desc", provenance="test")])
    legacy.meta = None
    code = doc.add_code(text="x")
    code.meta = described("code desc")
    table = two_row_table(doc)
    table.meta = described("table desc")
    for params in ({"blocked_meta_names": {"description"}}, {"allowed_meta_names": {"summary"}}):
        text = body(doc, **params)
        assert "desc" not in text
        assert "```\nx\n```" in text
        assert "| h |" in text


def test_excluded_items_write_no_description():
    doc = new_doc("Doc")
    add_text(doc, "kept")
    picture = doc.add_picture(image=data_image())
    picture.meta = PictureMeta(description=DescriptionMetaField(text="pic desc"))
    code = doc.add_code(text="x")
    code.meta = described("code desc")
    table = two_row_table(doc)
    table.meta = described("table desc")
    graph = doc.add_form(graph=GraphData(cells=[], links=[]))
    graph.meta = described("form desc")
    out = serialize(doc, labels={DocItemLabel.TEXT})
    assert body_of(out) == "kept"
    assert "desc" not in out
    assert_consistent(out)


def test_table_nested_in_a_rich_cell_writes_its_description_on_the_same_line():
    doc = new_doc("Doc")
    outer = doc.add_table(data=TableData(num_rows=1, num_cols=1))
    group = doc.add_group(parent=outer, label=GroupLabel.UNSPECIFIED)
    inner = add_table(doc, [cell("ih", 0, 0, header=True), cell("iv", 1, 0)], 2, 1, parent=group)
    inner.meta = described("inner desc")
    outer.data = TableData(num_rows=1, num_cols=1, table_cells=[cell("x", 0, 0, header=True, ref=group)])
    out = serialize(doc)
    assert body_of(out) == "| ih iv inner desc |\n| --- |"
    assert_consistent(out)


def test_table_nested_two_levels_deep_loses_the_innermost_description():
    doc = new_doc("Doc")
    outer = doc.add_table(data=TableData(num_rows=1, num_cols=1))
    first = doc.add_group(parent=outer, label=GroupLabel.UNSPECIFIED)
    inner = doc.add_table(data=TableData(num_rows=2, num_cols=1), parent=first)
    inner.meta = described("inner desc")
    second = doc.add_group(parent=inner, label=GroupLabel.UNSPECIFIED)
    deepest = add_table(doc, [cell("jh", 0, 0, header=True), cell("jv", 1, 0)], 2, 1, parent=second)
    deepest.meta = described("deep desc")
    inner.data = TableData(
        num_rows=2, num_cols=1, table_cells=[cell("ih", 0, 0, header=True), cell("x", 1, 0, ref=second)]
    )
    outer.data = TableData(num_rows=1, num_cols=1, table_cells=[cell("x", 0, 0, header=True, ref=first)])
    out = serialize(doc)
    assert body_of(out) == "| ih jh jv inner desc |\n| --- |"
    assert "deep desc" not in out
    assert_consistent(out)


def chart_picture(doc: DoclingDocument, parent, form: str, *, image: bool = True, caption: str | None = None):
    kwargs = {"parent": parent}
    if image:
        kwargs["image"] = data_image()
    if caption:
        kwargs["caption"] = doc.add_text(label=DocItemLabel.CAPTION, text=caption)
    chart = TabularChartMetaField(chart_data=chart_data(), title="Chart T")
    if form == "meta":
        picture = doc.add_picture(**kwargs)
        picture.meta = PictureMeta(tabular_chart=chart)
        return picture
    picture = doc.add_picture(annotations=[PictureTabularChartData(chart_data=chart_data(), title="Chart T")], **kwargs)
    picture.meta = None
    return picture


@pytest.mark.parametrize("form", ["meta", "legacy"])
def test_chart_of_a_picture_in_a_rich_cell_follows_the_image_and_caption(form: str):
    doc = new_doc("Doc")
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1))
    group = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    chart_picture(doc, group, form, caption="Cap")
    table.data = TableData(num_rows=1, num_cols=1, table_cells=[cell("x", 0, 0, header=True, ref=group)])
    out = serialize(doc)
    assert body_of(out) == "| ![Cap](asset:picture-0) Cap Chart T x y 1 2 |\n| --- |"
    assert body(doc, enable_chart_tables=False) == "| ![Cap](asset:picture-0) Cap |\n| --- |"
    assert_consistent(out)


@pytest.mark.parametrize("form", ["meta", "legacy"])
def test_chart_of_a_picture_in_an_inline_group_follows_the_image_and_caption(form: str):
    doc = new_doc("Doc")
    group = doc.add_inline_group()
    add_text(doc, "see ", parent=group)
    chart_picture(doc, group, form, caption="Cap")
    add_text(doc, " end", parent=group)
    out = serialize(doc)
    assert body_of(out) == "see ![Cap](asset:picture-0) Cap Chart T x y 1 2 end"
    assert body(doc, enable_chart_tables=False) == "see ![Cap](asset:picture-0) Cap end"
    assert_consistent(out)


@pytest.mark.parametrize("form", ["meta", "legacy"])
def test_chart_of_a_picture_without_image_in_a_rich_cell_and_blocked_chart(form: str):
    doc = new_doc("Doc")
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1))
    group = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    chart_picture(doc, group, form, image=False)
    table.data = TableData(num_rows=1, num_cols=1, table_cells=[cell("x", 0, 0, header=True, ref=group)])
    assert body(doc) == "| Chart T x y 1 2 |\n| --- |"
    assert body(doc, blocked_meta_names={"tabular_chart"}) == "|  |\n| --- |"


def add_floating(doc: DoclingDocument, kind: str, parent, caption: bool, footnote: bool, tag: str):
    graph = GraphData(cells=[], links=[])
    if kind == "table":
        item = add_table(doc, [cell(f"cell{tag}", 0, 0, header=True)], 1, 1, parent=parent)
    elif kind == "picture":
        item = doc.add_picture(image=data_image(), parent=parent)
    elif kind == "code":
        item = doc.add_code(text=f"code{tag}", parent=parent)
    elif kind == "key_values":
        item = doc.add_key_values(graph=graph, parent=parent)
    elif kind == "form":
        item = doc.add_form(graph=graph, parent=parent)
    else:
        item = doc.add_track(parent=parent)
        add_text(doc, f"cue{tag}", parent=item, source=TrackSource(start_time=1, end_time=2))
    if caption:
        item.captions.append(doc.add_text(label=DocItemLabel.CAPTION, text=f"caption{tag}", parent=None).get_ref())
    if footnote:
        item.footnotes.append(doc.add_text(label=DocItemLabel.FOOTNOTE, text=f"footnote{tag}", parent=None).get_ref())
    item.meta = (
        described(f"description{tag}")
        if kind != "picture"
        else PictureMeta(description=DescriptionMetaField(text=f"description{tag}"))
    )
    return item


def build_container(doc: DoclingDocument, container: str):
    if container == "top":
        return None, None
    if container == "list_item":
        _, items = add_items(doc, ["host"])
        return items[0], None
    if container == "nested_list":
        _, items = add_items(doc, ["outer"])
        _, inner = add_items(doc, ["inner"], parent=items[0])
        return inner[0], None
    group = doc.add_group(parent=None, label=GroupLabel.UNSPECIFIED)
    if container == "group":
        return group, None
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1))
    group.parent = table.get_ref()
    doc.body.children.remove(next(child for child in doc.body.children if child.cref == group.self_ref))
    table.children.append(group.get_ref())
    return group, (table, group)


@pytest.mark.parametrize("container", ["top", "list_item", "nested_list", "group", "rich_cell"])
@pytest.mark.parametrize("notes", [(True, False), (False, True), (True, True)], ids=["caption", "footnote", "both"])
@pytest.mark.parametrize("kind", ["table", "picture", "code", "key_values", "form", "track"])
def test_every_floating_item_in_every_container_serializes_each_text_once(kind, notes, container):
    caption, footnote = notes
    doc = new_doc("Doc")
    parent, rich = build_container(doc, container)
    add_floating(doc, kind, parent, caption, footnote, "X")
    if rich:
        table, group = rich
        table.data = TableData(num_rows=1, num_cols=1, table_cells=[cell("c", 0, 0, header=True, ref=group)])
    out = serialize(doc)
    assert_consistent(out)
    visible = body_of(out)
    assert visible.count("descriptionX") == 1
    assert visible.count("captionX") == int(caption)
    assert visible.count("footnoteX") == int(footnote)
    if kind == "code":
        assert visible.count("codeX") == 1
    if kind == "track":
        assert visible.count("cueX") == 1
    if kind == "table":
        assert visible.count("cellX") == 1
    assert PmdDocSerializer(doc=doc).serialize().text == out


def test_tables_nested_three_levels_keep_cell_text_but_lose_deep_satellites():
    doc = new_doc("Doc")
    parent = None
    tables = []
    groups = []
    for level in range(4):
        table = doc.add_table(data=TableData(num_rows=2, num_cols=2), parent=parent)
        table.captions.append(doc.add_text(label=DocItemLabel.CAPTION, text=f"cap{level}").get_ref())
        table.footnotes.append(doc.add_text(label=DocItemLabel.FOOTNOTE, text=f"fn{level}").get_ref())
        table.meta = described(f"desc{level}")
        tables.append(table)
        if level < 3:
            parent = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
            groups.append(parent)
    for level, table in enumerate(tables):
        cells = [
            cell(f"h{level}a", 0, 0, header=True),
            cell(f"h{level}b", 0, 1, header=True),
            cell(f"c{level}a", 1, 0),
            cell(f"c{level}b", 1, 1, ref=groups[level] if level < 3 else None),
        ]
        table.data = TableData(num_rows=2, num_cols=2, table_cells=cells)
    out = serialize(doc)
    assert_consistent(out)
    visible = body_of(out)
    expected_cells = [f"h{level}{side}" for level in range(4) for side in "ab"]
    expected_cells += [f"c{level}a" for level in range(4)] + ["c3b"]
    for token in expected_cells:
        assert visible.count(token) == 1
    for kept in ("cap0", "fn0", "desc0", "cap1", "fn1", "desc1"):
        assert visible.count(kept) == 1
    for lost in ("cap2", "fn2", "desc2", "cap3", "fn3", "desc3"):
        assert lost not in visible
