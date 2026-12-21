"""Test the page breaks of the pages without content.

A page declared in ``doc.pages`` that has no content, e.g. a page that failed to
parse, keeps its place in the exports: Markdown and DocTags give it a page break of
its own, and the HTML split page view shows it as an empty row.
"""

import re
from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image as PILImage

from docling_core.transforms.serializer.doclang import DocLangDocSerializer, DocLangParams
from docling_core.transforms.serializer.doctags import DocTagsDocSerializer, DocTagsParams
from docling_core.transforms.serializer.html import HTMLDocSerializer, HTMLOutputStyle, HTMLParams
from docling_core.transforms.serializer.markdown import MarkdownDocSerializer, MarkdownParams
from docling_core.types.doc.base import BoundingBox, Size
from docling_core.types.doc.doctags import DocTagsDocument
from docling_core.types.doc.document import (
    BaseMeta,
    ContentLayer,
    DoclingDocument,
    ProvenanceItem,
    RichTableCell,
    SummaryMetaField,
    TableCell,
    TableData,
)
from docling_core.types.doc.labels import DocItemLabel, GroupLabel

_PAGE_BREAK = "<!-- page break -->"
_TAG = re.compile(r"<[^>]+>")


def _prov(page_no: int) -> ProvenanceItem:
    return ProvenanceItem(page_no=page_no, bbox=BoundingBox(l=1, t=1, r=2, b=2), charspan=(0, 1))


def _text(page_no: int) -> str:
    return f"text on page {page_no}"


def _doc_with_pages(declared_pages: list[int], content_pages: list[int]) -> DoclingDocument:
    doc = DoclingDocument(name="pages")
    for page_no in declared_pages:
        doc.add_page(page_no=page_no, size=Size(width=100, height=100), image=None)
    for page_no in content_pages:
        doc.add_text(label=DocItemLabel.TEXT, text=_text(page_no), prov=_prov(page_no))
    return doc


def _split_md(markdown: str) -> list[str]:
    return [page.strip() for page in markdown.split(_PAGE_BREAK)]


def _split_doctags(doctags: str) -> list[str]:
    body = doctags.removeprefix("<doctag>").removesuffix("</doctag>")
    return [_TAG.sub("", page).strip() for page in body.split("<page_break>")]


def _split_html(html: str) -> list[str]:
    return [_TAG.sub("", page).strip() for page in re.findall(r"<div class='page'>\n(.*?)\n</div>", html, flags=re.S)]


def _md_pages(doc: DoclingDocument) -> list[str]:
    return _split_md(doc.export_to_markdown(page_break_placeholder=_PAGE_BREAK))


def _doctags_pages(doc: DoclingDocument) -> list[str]:
    return _split_doctags(doc.export_to_doctags(add_location=False))


def _html_pages(doc: DoclingDocument) -> list[str]:
    return _split_html(doc.export_to_html(split_page_view=True))


_all_exports = pytest.mark.parametrize(
    "export", [_md_pages, _doctags_pages, _html_pages], ids=["md", "doctags", "html"]
)

# the pages with content of a document that declares the pages 1 to 4
_content_of_four_pages = pytest.mark.parametrize(
    "content_pages",
    [[1, 2, 3, 4], [2, 3, 4], [1, 2, 3], [1, 4], [3], []],
    ids=["full", "blank-first", "blank-last", "gap", "single", "empty"],
)


# =============================================================================
# Test: Pages without content keep their place
# =============================================================================


@_all_exports
@_content_of_four_pages
def test_pages_without_content_keep_their_place(
    export: Callable[[DoclingDocument], list[str]], content_pages: list[int]
):
    """Every declared page takes one page of the export, with or without content."""
    doc = _doc_with_pages([1, 2, 3, 4], content_pages)

    assert export(doc) == [_text(page_no) if page_no in content_pages else "" for page_no in (1, 2, 3, 4)]


@_content_of_four_pages
def test_doctags_load_with_one_image_per_declared_page(content_pages: list[int]):
    """The exported DocTags pair with the page images, so the content returns to its page."""
    doc = _doc_with_pages([1, 2, 3, 4], content_pages)
    images: list[Path | PILImage.Image] = [PILImage.new("RGB", (100, 100)) for _ in doc.pages]

    doctags_doc = DocTagsDocument.from_multipage_doctags_and_images(doc.export_to_doctags(), images)
    loaded = DoclingDocument.load_from_doctags(doctags_doc)

    assert list(loaded.pages) == [1, 2, 3, 4]
    assert {item.text: item.prov[0].page_no for item in loaded.texts} == {_text(p): p for p in content_pages}


def test_md_page_breaks_of_pages_without_content_are_separate_blocks():
    doc = _doc_with_pages([1, 2, 3, 4], [1, 4])

    assert doc.export_to_markdown(page_break_placeholder=_PAGE_BREAK) == (
        f"{_text(1)}\n\n{_PAGE_BREAK}\n\n{_PAGE_BREAK}\n\n{_PAGE_BREAK}\n\n{_text(4)}"
    )


@pytest.mark.parametrize(("minified", "delim"), [(True, ""), (False, "\n")], ids=["minified", "human-friendly"])
def test_doctags_page_breaks_of_pages_without_content(minified: bool, delim: str):
    doc = _doc_with_pages([1, 2, 3, 4], [2])

    assert doc.export_to_doctags(add_location=False, minified=minified) == delim.join(
        ["<doctag><page_break>", f"<text>{_text(2)}</text>", "<page_break>", "<page_break>", "</doctag>"]
    )


def test_md_empty_placeholder_adds_nothing_for_pages_without_content():
    """An empty placeholder marks no page, so the pages without content leave no trace."""
    doc = _doc_with_pages([1, 2, 3, 4], [2, 4])

    assert doc.export_to_markdown(page_break_placeholder="") == f"{_text(2)}\n\n\n\n{_text(4)}"


@_all_exports
def test_page_breaks_are_bounded_by_the_declared_pages(export: Callable[[DoclingDocument], list[str]]):
    """A large page-number gap does not multiply the page breaks."""
    doc = _doc_with_pages([1, 2_000_000_000], [1, 2_000_000_000])

    assert export(doc) == [_text(1), _text(2_000_000_000)]


@_all_exports
def test_page_numbers_that_are_not_declared_add_no_page_break(export: Callable[[DoclingDocument], list[str]]):
    doc = _doc_with_pages([1, 5, 9], [1, 9])

    assert export(doc) == [_text(1), "", _text(9)]


@pytest.mark.parametrize("export", [_md_pages, _doctags_pages], ids=["md", "doctags"])
def test_page_transition_without_declared_pages_gets_a_page_break(export: Callable[[DoclingDocument], list[str]]):
    doc = _doc_with_pages([], [1, 2, 4])

    assert export(doc) == [_text(1), _text(2), _text(4)]


@pytest.mark.parametrize("export", [_md_pages, _doctags_pages], ids=["md", "doctags"])
def test_content_without_provenance_stays_on_the_first_declared_page(export: Callable[[DoclingDocument], list[str]]):
    """Content that no page can be told for does not change the number of pages of the export."""
    doc = _doc_with_pages([1, 2, 3], [])
    doc.add_text(label=DocItemLabel.TEXT, text="text without provenance")

    assert export(doc) == ["text without provenance", "", ""]


def test_md_page_with_furniture_only_counts_as_page_without_content():
    doc = _doc_with_pages([1, 2, 3], [])
    doc.add_text(label=DocItemLabel.TEXT, text=_text(1), prov=_prov(1))
    doc.add_text(label=DocItemLabel.PAGE_HEADER, text="header", prov=_prov(2), content_layer=ContentLayer.FURNITURE)
    doc.add_text(label=DocItemLabel.TEXT, text=_text(3), prov=_prov(3))

    assert _md_pages(doc) == [_text(1), "", _text(3)]


@_all_exports
def test_filtered_out_pages_add_no_page_break(export: Callable[[DoclingDocument], list[str]]):
    """The pages left out by `filter()` are not declared any more, so they take no place."""
    doc = _doc_with_pages([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]).filter(page_nrs={2, 3, 5})

    assert export(doc) == [_text(2), _text(3), _text(5)]


@_all_exports
def test_blank_page_inside_a_cross_page_list_gets_a_page_break(export: Callable[[DoclingDocument], list[str]]):
    doc = _doc_with_pages([1, 2, 3, 4], [])
    group = doc.add_list_group()
    for text, page_no in (("a", 1), ("b", 3)):
        doc.add_list_item(text=text, parent=group, prov=_prov(page_no))

    assert [page.removeprefix("- ") for page in export(doc)] == ["a", "", "b", ""]


def test_md_blank_page_inside_a_nested_list_keeps_indent():
    doc = _doc_with_pages([1, 2, 3], [])
    outer = doc.add_list_group()
    doc.add_list_item(text="outer one", parent=outer, prov=_prov(1))
    inner = doc.add_list_group(parent=outer)
    doc.add_list_item(text="inner a", parent=inner, prov=_prov(1))
    doc.add_list_item(text="inner b", parent=inner, prov=_prov(3))
    doc.add_list_item(text="outer two", parent=outer, prov=_prov(3))

    # each marker keeps the indentation that holds it inside the outer item
    assert f"\n\n    {_PAGE_BREAK}\n\n    {_PAGE_BREAK}\n\n" in doc.export_to_markdown(
        page_break_placeholder=_PAGE_BREAK
    )


def test_md_blank_page_inside_a_table_cell_keeps_the_row():
    """The page breaks inside a line of text stay on that line, so that the table is not interrupted."""
    doc = _doc_with_pages([1, 2, 3], [])
    table = doc.add_table(data=TableData(num_rows=2, num_cols=1), prov=_prov(1))
    group = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    for page_no in (1, 3):
        doc.add_text(parent=group, label=DocItemLabel.TEXT, text=_text(page_no), prov=_prov(page_no))
    header = TableCell(
        text="header", start_row_offset_idx=0, end_row_offset_idx=1, start_col_offset_idx=0, end_col_offset_idx=1
    )
    rich_cell = RichTableCell(
        text="",
        start_row_offset_idx=1,
        end_row_offset_idx=2,
        start_col_offset_idx=0,
        end_col_offset_idx=1,
        ref=group.get_ref(),
    )
    for cell in (header, rich_cell):
        doc.add_table_cell(table_item=table, cell=cell)

    rows = doc.export_to_markdown(page_break_placeholder=_PAGE_BREAK).splitlines()

    assert len(rows) == 3
    assert all(row.startswith("|") and row.endswith("|") for row in rows)
    assert f"{_PAGE_BREAK}{_PAGE_BREAK}" in rows[2]


def test_md_blank_page_inside_an_inline_group_keeps_the_paragraph():
    doc = _doc_with_pages([1, 2, 3], [])
    group = doc.add_inline_group()
    for page_no in (1, 3):
        doc.add_text(parent=group, label=DocItemLabel.TEXT, text=f"{_text(page_no)} ", prov=_prov(page_no))

    markdown = doc.export_to_markdown(page_break_placeholder=_PAGE_BREAK)

    assert markdown.strip() == f"{_text(1)} {_PAGE_BREAK}{_PAGE_BREAK}{_text(3)}"


# =============================================================================
# Test: Partial serialization
# =============================================================================


@pytest.mark.parametrize(
    "selection", [{"pages": {2, 3}}, {"start_idx": 1}, {"stop_idx": 3}], ids=["pages", "start_idx", "stop_idx"]
)
def test_partial_serialization_adds_no_leading_or_trailing_page_breaks(selection: dict):
    """Only a full serialization pads the pages before the first and after the last content page."""
    doc = _doc_with_pages([1, 2, 3, 4], [2, 3])

    md_ser = MarkdownDocSerializer(doc=doc, params=MarkdownParams(page_break_placeholder=_PAGE_BREAK, **selection))
    doctags_ser = DocTagsDocSerializer(doc=doc, params=DocTagsParams(add_location=False, **selection))
    html_ser = HTMLDocSerializer(doc=doc, params=HTMLParams(output_style=HTMLOutputStyle.SPLIT_PAGE, **selection))

    assert _split_md(md_ser.serialize().text) == [_text(2), _text(3)]
    assert _split_doctags(doctags_ser.serialize().text) == [_text(2), _text(3)]
    assert _split_html(html_ser.serialize().text) == [_text(2), _text(3)]


def test_selection_passed_to_serialize_adds_no_leading_or_trailing_page_breaks():
    """A selection for a single call counts like a selection in the parameters."""
    doc = _doc_with_pages([1, 2, 3, 4], [2, 3])

    md_ser = MarkdownDocSerializer(doc=doc, params=MarkdownParams(page_break_placeholder=_PAGE_BREAK))
    doctags_ser = DocTagsDocSerializer(doc=doc, params=DocTagsParams(add_location=False))

    assert _split_md(md_ser.serialize(pages={2, 3}).text) == [_text(2), _text(3)]
    assert _split_doctags(doctags_ser.serialize(pages={2, 3}).text) == [_text(2), _text(3)]


def test_layers_passed_to_serialize_decide_the_page_of_the_content():
    """The layers for a single call count like the layers in the parameters."""
    doc = _doc_with_pages([1, 2, 3], [1])
    doc.add_text(label=DocItemLabel.PAGE_HEADER, text="header", prov=_prov(2), content_layer=ContentLayer.FURNITURE)

    md_ser = MarkdownDocSerializer(doc=doc, params=MarkdownParams(page_break_placeholder=_PAGE_BREAK))
    doctags_ser = DocTagsDocSerializer(doc=doc, params=DocTagsParams(add_location=False))

    # the header is the only content, and it is on the second of the three pages
    assert _split_md(md_ser.serialize(layers={ContentLayer.FURNITURE}).text) == ["", "header", ""]
    assert _split_doctags(doctags_ser.serialize(layers={ContentLayer.FURNITURE}).text) == ["", "header", ""]


def test_meta_data_alone_gets_no_page_break():
    """Without the content of the items no page break is serialized, so none is added either."""
    doc = _doc_with_pages([1, 2, 3], [1, 2, 3])
    for item in doc.texts:
        item.meta = BaseMeta(summary=SummaryMetaField(text="summary"))

    md_params = MarkdownParams(page_break_placeholder=_PAGE_BREAK, include_non_meta=False)
    doctags_params = DocTagsParams(include_non_meta=False)

    assert _PAGE_BREAK not in MarkdownDocSerializer(doc=doc, params=md_params).serialize().text
    assert "<page_break>" not in DocTagsDocSerializer(doc=doc, params=doctags_params).serialize().text


@pytest.mark.parametrize(
    ("content_pages", "selection", "expected"),
    [
        ([1, 2, 3, 4, 5], {}, 4),
        ([2, 4], {}, 4),
        ([2, 3], {"pages": {2, 3}}, 1),
        ([2, 4], {"pages": {2, 4}}, 2),
        ([1, 5], {"pages": {1, 5}}, 4),
        ([1, 2, 4, 5], {"start_idx": 1, "stop_idx": 3}, 4),
    ],
    ids=["full", "blank-pages", "pages", "pages-around-a-blank-page", "pages-apart", "element-range"],
)
def test_md_and_doctags_have_as_many_page_breaks_as_doclang(content_pages: list[int], selection: dict, expected: int):
    """The formats follow one rule, also when only a part of the document is serialized."""
    doc = _doc_with_pages([1, 2, 3, 4, 5], content_pages)

    md_ser = MarkdownDocSerializer(doc=doc, params=MarkdownParams(page_break_placeholder=_PAGE_BREAK, **selection))
    doctags_ser = DocTagsDocSerializer(doc=doc, params=DocTagsParams(**selection))
    doclang_ser = DocLangDocSerializer(doc=doc, params=DocLangParams(**selection))

    assert doclang_ser.serialize().text.count("<page_break") == expected
    assert md_ser.serialize().text.count(_PAGE_BREAK) == expected
    assert doctags_ser.serialize().text.count("<page_break>") == expected


def test_html_split_page_view_of_an_element_range_fills_the_gap_only():
    doc = _doc_with_pages([1, 2, 3, 4, 5], [2, 4, 5])

    html = doc.export_to_html(split_page_view=True, from_element=1, to_element=3)

    assert _split_html(html) == [_text(2), "", _text(4)]


def test_html_split_page_view_of_an_element_range_keeps_content_without_provenance():
    doc = _doc_with_pages([1, 2], [])
    doc.add_text(label=DocItemLabel.TEXT, text="text without provenance")
    for page_no in (1, 2):
        doc.add_text(label=DocItemLabel.TEXT, text=_text(page_no), prov=_prov(page_no))

    html = doc.export_to_html(split_page_view=True, from_element=0, to_element=2)

    assert _split_html(html) == ["text without provenance"]


def test_html_split_page_view_of_an_element_range_without_content_has_no_row():
    doc = _doc_with_pages([1, 2, 3], [1, 3])

    assert _split_html(doc.export_to_html(split_page_view=True, from_element=10)) == []


def test_html_split_page_view_of_selected_pages_shows_no_other_page():
    """A selected page without content gets a row, a page that is not selected gets none."""
    doc = _doc_with_pages([1, 2, 3, 4, 5], [2, 3, 4, 5])
    ser = HTMLDocSerializer(doc=doc, params=HTMLParams(output_style=HTMLOutputStyle.SPLIT_PAGE, pages={1, 2, 5}))

    assert _split_html(ser.serialize().text) == ["", _text(2), _text(5)]


@pytest.mark.parametrize(
    ("page_no", "expected"),
    [(1, [_text(1)]), (2, [""]), (99, [])],
    ids=["content", "blank", "undeclared"],
)
def test_html_split_page_view_of_a_selected_page(page_no: int, expected: list[str]):
    doc = _doc_with_pages([1, 2, 3], [1, 3])

    assert _split_html(doc.export_to_html(split_page_view=True, page_no=page_no)) == expected


# =============================================================================
# Test: Document page count verification
# =============================================================================


def test_normal_4pages_has_all_pages():
    """Test that normal_4pages.json has all 4 pages."""
    src = Path("./tests/data/doc/normal_4pages.json")
    doc = DoclingDocument.load_from_json(src)

    page_numbers = list(doc.pages.keys())

    assert len(page_numbers) == 4, f"Expected 4 pages in normal_4pages.json, got {len(page_numbers)}"
    assert page_numbers == [
        1,
        2,
        3,
        4,
    ], f"Expected pages [1, 2, 3, 4], got {page_numbers}"


def test_skipped_2pages_has_all_pages_including_failed():
    """Test that skipped_2pages.json has all 4 pages (pages 2 and 3 failed to parse but are still present)."""
    src = Path("./tests/data/doc/skipped_2pages.json")
    doc = DoclingDocument.load_from_json(src)

    page_numbers = list(doc.pages.keys())

    # the failed pages are present in the pages dict as well
    assert len(page_numbers) == 4, f"Expected 4 pages in skipped_2pages.json, got {len(page_numbers)}"
    assert page_numbers == [1, 2, 3, 4], f"Expected pages [1, 2, 3, 4], got {page_numbers}"


def test_skipped_1page_has_all_pages_including_failed():
    """Test that skipped_1page.json has all 3 pages (page 2 failed to parse but is still present)."""
    src = Path("./tests/data/doc/skipped_1page.json")
    doc = DoclingDocument.load_from_json(src)

    page_numbers = list(doc.pages.keys())

    # the failed page is present in the pages dict as well
    assert len(page_numbers) == 3, f"Expected 3 pages in skipped_1page.json, got {len(page_numbers)}"
    assert page_numbers == [1, 2, 3], f"Expected pages [1, 2, 3], got {page_numbers}"


# =============================================================================
# Test: DocTags page break count
# =============================================================================


def test_doctags_page_breaks_normal():
    """Test that normal 4-page document has 3 page breaks in doctags output."""
    src = Path("./tests/data/doc/normal_4pages.json")
    doc = DoclingDocument.load_from_json(src)

    doctags_output = doc.export_to_doctags()
    page_break_count = doctags_output.count("<page_break>")

    assert page_break_count == 3, f"Expected 3 page breaks for 4-page document, got {page_break_count}"


def test_doctags_page_breaks_skipped_2pages():
    """Test that document with 2 skipped pages has 3 page breaks in doctags output.

    The skipped_2pages.json document has content on pages 1 and 4 only (pages 2
    and 3 failed to parse), but should still generate 3 page breaks to indicate
    the page transitions from 1->2->3->4.
    """
    src = Path("./tests/data/doc/skipped_2pages.json")
    doc = DoclingDocument.load_from_json(src)

    doctags_output = doc.export_to_doctags()
    page_break_count = doctags_output.count("<page_break>")

    # 3 page breaks (1->2, 2->3, 3->4) although pages 2 and 3 have no content;
    # a single page break (1->4) would hide them
    assert page_break_count == 3, f"Expected 3 page breaks for document with 2 skipped pages, got {page_break_count}"


def test_doctags_page_breaks_skipped_1page():
    """Test that document with 1 skipped page has 2 page breaks in doctags output.

    The skipped_1page.json document has content on pages 1 and 3 only (page 2
    failed to parse), but should still generate 2 page breaks to indicate
    the page transitions from 1->2->3.
    """
    src = Path("./tests/data/doc/skipped_1page.json")
    doc = DoclingDocument.load_from_json(src)

    doctags_output = doc.export_to_doctags()
    page_break_count = doctags_output.count("<page_break>")

    # 2 page breaks (1->2, 2->3) although page 2 has no content;
    # a single page break (1->3) would hide it
    assert page_break_count == 2, f"Expected 2 page breaks for document with 1 skipped page, got {page_break_count}"


# =============================================================================
# Test: Markdown page break count
# =============================================================================


def test_markdown_page_breaks_normal():
    """Test that normal 4-page document has 3 page breaks in markdown output."""
    src = Path("./tests/data/doc/normal_4pages.json")
    doc = DoclingDocument.load_from_json(src)

    markdown_output = doc.export_to_markdown(page_break_placeholder="---PAGE BREAK---")
    page_break_count = markdown_output.count("---PAGE BREAK---")

    assert page_break_count == 3, f"Expected 3 page breaks for 4-page document, got {page_break_count}"


def test_markdown_page_breaks_skipped_2pages():
    """Test that document with 2 skipped pages has 3 page breaks in markdown output."""
    src = Path("./tests/data/doc/skipped_2pages.json")
    doc = DoclingDocument.load_from_json(src)

    markdown_output = doc.export_to_markdown(page_break_placeholder="---PAGE BREAK---")
    page_break_count = markdown_output.count("---PAGE BREAK---")

    # 3 page breaks (1->2, 2->3, 3->4) although pages 2 and 3 have no content
    assert page_break_count == 3, f"Expected 3 page breaks for document with 2 skipped pages, got {page_break_count}"


def test_markdown_page_breaks_skipped_1page():
    """Test that document with 1 skipped page has 2 page breaks in markdown output."""
    src = Path("./tests/data/doc/skipped_1page.json")
    doc = DoclingDocument.load_from_json(src)

    markdown_output = doc.export_to_markdown(page_break_placeholder="---PAGE BREAK---")
    page_break_count = markdown_output.count("---PAGE BREAK---")

    # 2 page breaks (1->2, 2->3) although page 2 has no content
    assert page_break_count == 2, f"Expected 2 page breaks for document with 1 skipped page, got {page_break_count}"


# =============================================================================
# Test: HTML split_page_view table row count
# =============================================================================


def test_html_split_page_view_normal():
    """Test that normal 4-page document has 4 page divs in HTML split_page_view."""
    src = Path("./tests/data/doc/normal_4pages.json")
    doc = DoclingDocument.load_from_json(src)

    html_output = doc.export_to_html(split_page_view=True)
    # Count page divs instead of tr tags to avoid counting nested tables
    page_div_count = html_output.count("<div class='page'>")

    assert page_div_count == 4, f"Expected 4 page divs for 4-page document, got {page_div_count}"


def test_html_split_page_view_skipped_2pages():
    """Test that document with 2 skipped pages has 4 page divs in HTML split_page_view.

    The skipped_2pages.json document has content on pages 1 and 4 only (pages 2
    and 3 failed to parse), but should still generate 4 page divs to maintain
    page number alignment with physical PDF pages.
    """
    src = Path("./tests/data/doc/skipped_2pages.json")
    doc = DoclingDocument.load_from_json(src)

    html_output = doc.export_to_html(split_page_view=True)
    # Count page divs (all use same structure now)
    page_div_count = html_output.count("<div class='page'>")

    # Should have 4 page divs (pages 1, 2, 3, 4) even though pages 2 and 3 have no content
    assert page_div_count == 4, f"Expected 4 page divs for document with 2 skipped pages, got {page_div_count}"


def test_html_split_page_view_skipped_1page():
    """Test that document with 1 skipped page has 3 page divs in HTML split_page_view.

    The skipped_1page.json document has content on pages 1 and 3 only (page 2
    failed to parse), but should still generate 3 page divs to maintain
    page number alignment with physical PDF pages.
    """
    src = Path("./tests/data/doc/skipped_1page.json")
    doc = DoclingDocument.load_from_json(src)

    html_output = doc.export_to_html(split_page_view=True)
    # Count page divs (all use same structure now)
    page_div_count = html_output.count("<div class='page'>")

    # Should have 3 page divs (pages 1, 2, 3) even though page 2 has no content
    assert page_div_count == 3, f"Expected 3 page divs for document with 1 skipped page, got {page_div_count}"
