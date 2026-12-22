"""Tests for block quotes: ``BlockQuoteGroup``, its serializers, chunking and the schema projector."""

from pathlib import Path

import pytest
from pydantic import AnyUrl

from docling_core.compat import project_to
from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.transforms.serializer.doclang import DocLangDocSerializer, DocLangParams
from docling_core.transforms.serializer.doctags import DocTagsDocSerializer, DocTagsParams
from docling_core.transforms.serializer.latex import LaTeXDocSerializer, LaTeXParams
from docling_core.transforms.serializer.markdown import MarkdownDocSerializer, MarkdownParams
from docling_core.types.doc import (
    BlockQuoteGroup,
    BoundingBox,
    ContentLayer,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    GroupLabel,
    ProvenanceItem,
    RichTableCell,
    Size,
    TableCell,
    TableData,
)
from docling_core.types.doc.document import CURRENT_VERSION

from .test_data_gen_flag import GEN_TEST_DATA

GT_DIR = Path(__file__).parent / "data" / "doc"

CITE = "https://example.org/judgments/2017/5#para45"
ATTRIBUTION = "Section 1, Example Act 2017"


def _verify(exp_file: Path, actual: str) -> None:
    if GEN_TEST_DATA:
        exp_file.write_text(f"{actual}\n", encoding="utf-8")
    else:
        assert actual == exp_file.read_text(encoding="utf-8").rstrip()


def _build_doc() -> DoclingDocument:
    """A judgment passage that quotes a provision: nested list, nested quote, attribution."""
    doc = DoclingDocument(name="block_quote")
    doc.add_title(text="Judgment")
    doc.add_text(label=DocItemLabel.TEXT, text="The provision reads as follows.")

    quote = doc.add_block_quote_group(cite=AnyUrl(CITE))
    doc.add_text(label=DocItemLabel.TEXT, text="A person commits an offence if the person:", parent=quote)
    lst = doc.add_list_group(parent=quote)
    doc.add_list_item(text="does an act; and", marker="(a)", enumerated=True, parent=lst)
    doc.add_list_item(text="intends the result.", marker="(b)", enumerated=True, parent=lst)
    inner = doc.add_block_quote_group(parent=quote)
    doc.add_text(label=DocItemLabel.TEXT, text="A nested quotation inside the provision.", parent=inner)
    attribution = doc.add_text(label=DocItemLabel.CAPTION, text=ATTRIBUTION, parent=quote)
    quote.captions.append(attribution.get_ref())

    doc.add_text(label=DocItemLabel.TEXT, text="The court agreed.")
    plain = doc.add_group(label=GroupLabel.BLOCK_QUOTE)
    doc.add_text(label=DocItemLabel.TEXT, text="A quote without source or attribution.", parent=plain)
    return doc


def test_add_group_and_insert_group_route_to_block_quote_group():
    doc = DoclingDocument(name="t")
    group = doc.add_group(label=GroupLabel.BLOCK_QUOTE, name="quote")
    assert isinstance(group, BlockQuoteGroup)
    assert group.name == "quote"
    assert group.cite is None
    assert group.captions == []

    inserted = doc.insert_group(sibling=group, label=GroupLabel.BLOCK_QUOTE, after=False)
    assert isinstance(inserted, BlockQuoteGroup)
    assert doc.body.children[0].resolve(doc) is inserted

    with_cite = doc.insert_block_quote_group(sibling=group, cite=AnyUrl(CITE))
    assert isinstance(with_cite, BlockQuoteGroup)
    assert str(with_cite.cite) == CITE
    assert doc.body.children[2].resolve(doc) is with_cite


def test_block_quote_factories_honor_name_and_content_layer():
    """A quote in the furniture layer (a pull quote in a margin) keeps its name and layer."""
    doc = DoclingDocument(name="t")
    added = doc.add_block_quote_group(name="pull quote", content_layer=ContentLayer.FURNITURE)
    assert added.name == "pull quote"
    assert added.content_layer == ContentLayer.FURNITURE

    inserted = doc.insert_block_quote_group(sibling=added, name="margin", content_layer=ContentLayer.FURNITURE)
    assert inserted.name == "margin"
    assert inserted.content_layer == ContentLayer.FURNITURE
    assert doc.body.children[1].resolve(doc) is inserted


def test_repair_referenced_orphans_reattaches_attribution():
    """An attribution the quote references but does not list as a child is repaired like a caption."""
    doc_dict = {
        "schema_name": "DoclingDocument",
        "version": CURRENT_VERSION,
        "name": "orphan_attribution",
        "body": {"self_ref": "#/body", "children": [{"$ref": "#/groups/0"}], "name": "_root_", "label": "unspecified"},
        "groups": [
            {
                "self_ref": "#/groups/0",
                "parent": {"$ref": "#/body"},
                "children": [{"$ref": "#/texts/0"}],
                "label": "block_quote",
                "captions": [{"$ref": "#/texts/1"}],
            }
        ],
        "texts": [
            {"self_ref": "#/texts/0", "parent": {"$ref": "#/groups/0"}, "label": "text", "orig": "q", "text": "q"},
            {"self_ref": "#/texts/1", "parent": {"$ref": "#/groups/0"}, "label": "caption", "orig": "a", "text": "a"},
        ],
    }
    doc = DoclingDocument.model_validate(doc_dict)
    assert isinstance(doc.groups[0], BlockQuoteGroup)

    assert doc._repair_referenced_orphans() == 1
    assert [ref.cref for ref in doc.groups[0].children] == ["#/texts/0", "#/texts/1"]
    assert doc._repair_referenced_orphans() == 0
    doc._validate_rules()


def test_json_round_trip_keeps_subtype_cite_and_attribution():
    doc = _build_doc()
    loaded = DoclingDocument.model_validate_json(doc.model_dump_json())

    quote = loaded.groups[0]
    assert isinstance(quote, BlockQuoteGroup)
    assert str(quote.cite) == CITE
    assert quote.caption_text(loaded) == ATTRIBUTION
    assert quote.captions[0] == quote.children[-1]

    assert isinstance(loaded.groups[2], BlockQuoteGroup)  # the nested quote
    assert isinstance(loaded.groups[3], BlockQuoteGroup)  # the plain quote
    assert loaded.groups[3].cite is None


def test_html_export():
    _verify(GT_DIR / "block_quote.gt.html", _build_doc().export_to_html())


def test_html_cite_attribute_is_escaped():
    doc = DoclingDocument(name="t")
    quote = doc.add_block_quote_group(cite=AnyUrl("https://example.org/?a=1&b=2"))
    doc.add_text(label=DocItemLabel.TEXT, text="Quoted.", parent=quote)
    assert '<blockquote cite="https://example.org/?a=1&amp;b=2">' in doc.export_to_html()


def test_markdown_export():
    _verify(GT_DIR / "block_quote.gt.md", _build_doc().export_to_markdown())


def test_markdown_quote_in_table_cell_is_one_line():
    """A quote in a table cell keeps one marker; its blocks join on the cell's single line."""
    doc = DoclingDocument(name="t")
    table = doc.add_table(data=TableData(num_rows=1, num_cols=2))
    cell = doc.add_group(label=GroupLabel.UNSPECIFIED, parent=table)
    doc.add_text(label=DocItemLabel.TEXT, text="Text:", parent=cell)
    quote = doc.add_block_quote_group(parent=cell)
    doc.add_text(label=DocItemLabel.TEXT, text="First para.", parent=quote)
    doc.add_text(label=DocItemLabel.TEXT, text="Second para.", parent=quote)
    attribution = doc.add_text(label=DocItemLabel.CAPTION, text="Author", parent=quote)
    quote.captions.append(attribution.get_ref())
    doc.add_table_cell(
        table,
        TableCell(
            start_row_offset_idx=0, end_row_offset_idx=1, start_col_offset_idx=0, end_col_offset_idx=1, text="(1)"
        ),
    )
    doc.add_table_cell(
        table,
        RichTableCell(
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=1,
            end_col_offset_idx=2,
            ref=cell.get_ref(),
        ),
    )
    markdown = doc.export_to_markdown()
    assert "| Text: > First para. Second para. \u2014 Author |" in " ".join(markdown.split())
    assert "> >" not in markdown


def test_attribution_dash_is_normalized():
    """A source dash on the attribution is replaced, never doubled, and never a bare hyphen."""
    doc = DoclingDocument(name="t")
    for text in ("- Author", "\u2014 Author", "Author"):
        quote = doc.add_block_quote_group()
        doc.add_text(label=DocItemLabel.TEXT, text="Quoted.", parent=quote)
        attribution = doc.add_text(label=DocItemLabel.CAPTION, text=text, parent=quote)
        quote.captions.append(attribution.get_ref())
    markdown = doc.export_to_markdown()
    assert markdown.count("> \u2014 Author") == 3
    assert "> -" not in markdown
    latex = LaTeXDocSerializer(doc=doc).serialize().text
    assert latex.count("\\hfill--- Author") == 3


def test_latex_export():
    _verify(GT_DIR / "block_quote.gt.tex", LaTeXDocSerializer(doc=_build_doc()).serialize().text)


def _build_attributed_quote(*, cite: str | None = None, layer: ContentLayer | None = None) -> DoclingDocument:
    doc = DoclingDocument(name="attributed_quote")
    quote = doc.add_block_quote_group(cite=AnyUrl(cite) if cite else None)
    doc.add_text(label=DocItemLabel.TEXT, text="Quoted.", parent=quote)
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Author", parent=quote, content_layer=layer)
    quote.captions.append(caption.get_ref())
    return doc


@pytest.mark.parametrize("cite", ["javascript:alert(1)", "data:text/html,x"])
def test_unsafe_cite_scheme_does_not_become_a_link(cite: str):
    doc = _build_attributed_quote(cite=cite)

    assert MarkdownDocSerializer(doc=doc).serialize().text == "> Quoted.\n>\n> \u2014 Author"
    latex = LaTeXDocSerializer(doc=doc).serialize().text
    assert "\\hfill--- Author\n" in latex
    assert cite not in latex


def test_attribution_link_honors_include_hyperlinks():
    doc = _build_attributed_quote(cite="https://example.org/source")

    markdown = MarkdownDocSerializer(doc=doc, params=MarkdownParams(include_hyperlinks=False)).serialize().text
    assert markdown == "> Quoted.\n>\n> \u2014 Author"
    latex = LaTeXDocSerializer(doc=doc, params=LaTeXParams(include_hyperlinks=False)).serialize().text
    assert "\\hfill--- Author\n" in latex


def test_transparent_quote_honors_the_layer_filter_for_the_attribution():
    doc = _build_attributed_quote(layer=ContentLayer.FURNITURE)

    for serializer_cls, params_cls in (
        (DocLangDocSerializer, DocLangParams),
        (DocTagsDocSerializer, DocTagsParams),
    ):
        assert "Author" in serializer_cls(doc=doc).serialize().text
        body_only = serializer_cls(doc=doc, params=params_cls(layers={ContentLayer.BODY})).serialize().text
        assert "Quoted." in body_only
        assert "Author" not in body_only


def test_markdown_quote_in_list_item_is_indented_to_the_item_content():
    doc = DoclingDocument(name="quote_in_list")
    items = doc.add_list_group()
    first = doc.add_list_item("Item one", parent=items)
    quote = doc.add_block_quote_group(parent=first)
    doc.add_text(label=DocItemLabel.TEXT, text="Quoted.", parent=quote)
    doc.add_list_item("Item two", parent=items)

    assert doc.export_to_markdown() == "- Item one\n\n  > Quoted.\n\n- Item two"


def test_attribution_only_quote_keeps_a_figure_around_the_figcaption():
    """A quote with an attribution but no quoted blocks still nests the figcaption in a figure."""
    doc = DoclingDocument(name="t")
    quote = doc.add_block_quote_group(cite=AnyUrl(CITE))
    attribution = doc.add_text(label=DocItemLabel.CAPTION, text=ATTRIBUTION, parent=quote)
    quote.captions.append(attribution.get_ref())

    html = doc.export_to_html(html_head="")
    assert f'<figure><blockquote cite="{CITE}"></blockquote><figcaption>' in html
    assert ATTRIBUTION in html
    assert doc.export_to_markdown() == f"> \u2014 [{ATTRIBUTION}]({CITE})"


def test_empty_quote_renders_nothing():
    doc = DoclingDocument(name="t")
    doc.add_text(label=DocItemLabel.TEXT, text="Before.")
    doc.add_block_quote_group(cite=AnyUrl(CITE))
    doc.add_text(label=DocItemLabel.TEXT, text="After.")

    assert doc.export_to_markdown() == "Before.\n\nAfter."
    assert "blockquote" not in doc.export_to_html(html_head="")


def test_doctags_export_is_transparent():
    _verify(GT_DIR / "block_quote.gt.dt", _build_doc().export_to_doctags())


def test_doclang_named_groups_round_trip():
    doc = _build_doc()
    text = doc.export_to_doclang(add_named_groups=True)
    _verify(GT_DIR / "block_quote.gt.dclang", text)

    loaded = DocLangDocDeserializer().deserialize_str(text)
    quote = loaded.groups[0]
    assert isinstance(quote, BlockQuoteGroup)
    child_texts = [child.resolve(loaded).text for child in quote.children if child.cref.startswith("#/texts/")]
    assert child_texts[0] == "A person commits an offence if the person:"
    assert child_texts[-1] == ATTRIBUTION


def test_doclang_default_export_keeps_page_break_inside_quote():
    """With the default (transparent) DocLang params, a quote that crosses a page keeps its page break."""
    doc = DoclingDocument(name="t")
    for page_no in (1, 2):
        doc.add_page(page_no=page_no, size=Size(width=100, height=100), image=None)

    def prov(page_no: int) -> ProvenanceItem:
        return ProvenanceItem(
            page_no=page_no,
            bbox=BoundingBox.from_tuple((1, 2, 3, 4), origin=CoordOrigin.BOTTOMLEFT),
            charspan=(0, 1),
        )

    quote = doc.add_block_quote_group(cite=AnyUrl(CITE))
    doc.add_text(label=DocItemLabel.TEXT, text="First page.", parent=quote, prov=prov(1))
    doc.add_text(label=DocItemLabel.TEXT, text="Second page.", parent=quote, prov=prov(2))
    attribution = doc.add_text(label=DocItemLabel.CAPTION, text=ATTRIBUTION, parent=quote, prov=prov(2))
    quote.captions.append(attribution.get_ref())

    text = doc.export_to_doclang()
    assert "<block_quote" not in text
    assert text.index("First page.") < text.index("<page_break") < text.index("Second page.") < text.index(ATTRIBUTION)
    assert text.count("<page_break") == 1


def test_hierarchical_chunker_keeps_quote_and_attribution_together():
    chunks = list(HierarchicalChunker().chunk(_build_doc()))
    texts = [chunk.text for chunk in chunks]
    quote_chunk = next(text for text in texts if "A person commits an offence" in text)
    assert "does an act" in quote_chunk
    assert "A nested quotation" in quote_chunk
    assert ATTRIBUTION in quote_chunk
    assert sum(ATTRIBUTION in text for text in texts) == 1


def test_delete_items_keeps_attribution_reference_in_sync():
    doc = _build_doc()
    intro = doc.texts[1]
    assert intro.text == "The provision reads as follows."
    doc.delete_items(node_items=[intro])

    quote = doc.groups[0]
    assert isinstance(quote, BlockQuoteGroup)
    assert quote.caption_text(doc) == ATTRIBUTION
    assert quote.captions[0] == quote.children[-1]


@pytest.mark.parametrize("target_version", ["1.13.0", "1.12.0", "1.11.0", "1.10.0"])
def test_projection_to_older_schema_keeps_content_in_order(target_version: str):
    doc = _build_doc()
    projected = project_to(doc, target_version=target_version)

    assert not any(isinstance(group, BlockQuoteGroup) for group in projected.groups)
    assert all(group.label == GroupLabel.UNSPECIFIED for group in projected.groups if group.label != GroupLabel.LIST)
    markdown = projected.export_to_markdown()
    assert ">" not in markdown
    assert markdown.index("A nested quotation") < markdown.index(ATTRIBUTION) < markdown.index("The court agreed.")
