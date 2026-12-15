from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import Field

from docling_core.transforms.chunker import HierarchicalChunker
from docling_core.transforms.chunker.base import BaseChunk, BaseChunker, BaseMeta
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
    DocChunk,
    TripletTableSerializer,
)
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.transforms.serializer.html import HTMLDocSerializer
from docling_core.transforms.serializer.markdown import MarkdownParams, MarkdownTableSerializer
from docling_core.types.doc import (
    ContentLayer,
    DocItemLabel,
    DoclingDocument,
    DocumentOrigin,
    GroupLabel,
    PictureItem,
    RichTableCell,
    TableData,
    TextItem,
)

from .test_utils import assert_or_generate_json_ground_truth, build_single_cell_rich_table_doc


def test_chunk():
    with open("tests/data/chunker/0_inp_dl_doc.json", encoding="utf-8") as f:
        data_json = f.read()
    dl_doc = DoclingDocument.model_validate_json(data_json)
    chunker = HierarchicalChunker(
        merge_list_items=True,
    )
    chunks = chunker.chunk(dl_doc=dl_doc)
    act_data = dict(root=[DocChunk.model_validate(n).export_json_dict() for n in chunks])
    assert_or_generate_json_ground_truth(act_data, "tests/data/chunker/0_out_chunks.json")


@pytest.mark.parametrize("kind", ["title", "section_header"])
@pytest.mark.parametrize("body", ["Body.", ""])
@pytest.mark.parametrize("prefix", ["Energy ", ""])
def test_rich_heading_chunk_metadata(kind: str, body: str, prefix: str) -> None:
    doc = DoclingDocument(name="rich-heading")
    heading = doc.add_title(text="") if kind == "title" else doc.add_heading(text="", level=1)
    parent = doc.add_inline_group(parent=heading) if prefix else heading
    if prefix:
        doc.add_text(label=DocItemLabel.TEXT, text=prefix, parent=parent)
    doc.add_text(label=DocItemLabel.FORMULA, text="E=mc^2", parent=parent)
    if body:
        doc.add_text(label=DocItemLabel.TEXT, text=body)
    chunks = [DocChunk.model_validate(chunk) for chunk in HierarchicalChunker(always_emit_headings=True).chunk(doc)]
    assert len(chunks) == 1
    assert chunks[0].text == body
    assert chunks[0].meta.headings == [f"{prefix}$E=mc^2$"]


@pytest.mark.parametrize("kind", ["title", "section_header"])
@pytest.mark.parametrize("following", ["paragraph", "subsection"])
def test_rich_heading_with_body_children_chunk_metadata(kind: str, following: str) -> None:
    """A rich heading with body children is chunk context for the body, not a body chunk of its own."""
    doc = DoclingDocument(name="rich-heading")
    heading = doc.add_title(text="") if kind == "title" else doc.add_heading(text="", level=1)
    inline = doc.add_inline_group(parent=heading)
    doc.add_text(label=DocItemLabel.TEXT, text="Energy ", parent=inline)
    doc.add_text(label=DocItemLabel.FORMULA, text="E=mc^2", parent=inline)
    body_parent = doc.add_heading(text="Subsection", level=4, parent=heading) if following == "subsection" else heading
    doc.add_text(label=DocItemLabel.TEXT, text="Body.", parent=body_parent)

    chunks = [DocChunk.model_validate(chunk) for chunk in HierarchicalChunker(always_emit_headings=True).chunk(doc)]

    assert [chunk.text for chunk in chunks] == ["Body."]
    expected_headings = ["Energy $E=mc^2$"] + (["Subsection"] if following == "subsection" else [])
    assert chunks[0].meta.headings == expected_headings


def test_rich_heading_takes_only_its_leading_inline_group_as_title() -> None:
    """A second inline group under a rich heading is body content, not part of the heading."""
    doc = DoclingDocument(name="rich-heading")
    heading = doc.add_heading(text="", level=1)
    title_group = doc.add_inline_group(parent=heading)
    doc.add_text(label=DocItemLabel.TEXT, text="Energy ", parent=title_group)
    doc.add_text(label=DocItemLabel.FORMULA, text="E=mc^2", parent=title_group)
    body_group = doc.add_inline_group(parent=heading)
    doc.add_text(label=DocItemLabel.TEXT, text="Second ", parent=body_group)
    doc.add_text(label=DocItemLabel.TEXT, text="group", parent=body_group)

    assert doc.export_to_markdown() == "## Energy $E=mc^2$\n\nSecond group"
    chunks = [DocChunk.model_validate(chunk) for chunk in HierarchicalChunker().chunk(doc)]
    assert [(chunk.text, chunk.meta.headings) for chunk in chunks] == [("Second group", ["Energy $E=mc^2$"])]


def test_rich_heading_is_emitted_before_a_sibling_heading() -> None:
    doc = DoclingDocument(name="rich-heading")
    heading = doc.add_heading(text="", level=1)
    inline = doc.add_inline_group(parent=heading)
    doc.add_text(label=DocItemLabel.TEXT, text="Energy ", parent=inline)
    doc.add_text(label=DocItemLabel.FORMULA, text="E=mc^2", parent=inline)
    doc.add_heading(text="Next", level=1)
    doc.add_text(label=DocItemLabel.TEXT, text="Body.")

    chunks = [DocChunk.model_validate(chunk) for chunk in HierarchicalChunker(always_emit_headings=True).chunk(doc)]
    assert [chunk.text for chunk in chunks] == ["", "Body."]
    assert [chunk.meta.headings for chunk in chunks] == [["Energy $E=mc^2$"], ["Next"]]


def test_heading_in_rich_table_cell_does_not_scope_following_content() -> None:
    doc = DoclingDocument(name="heading-in-cell")
    section = doc.add_heading(text="Pricing", level=1)
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1), parent=section)
    cell = doc.add_group(parent=table, label=GroupLabel.UNSPECIFIED)
    doc.add_heading(text="Basic plan", level=1, parent=cell)
    doc.add_text(label=DocItemLabel.TEXT, text="Ten dollars per month.", parent=cell)
    doc.add_table_cell(
        table_item=table,
        cell=RichTableCell(
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=0,
            end_col_offset_idx=1,
            ref=cell.get_ref(),
            text="",
        ),
    )
    doc.add_text(label=DocItemLabel.TEXT, text="All prices exclude tax.", parent=section)

    chunks = [DocChunk.model_validate(chunk) for chunk in HierarchicalChunker().chunk(doc)]
    assert [chunk.meta.headings for chunk in chunks] == [["Pricing"], ["Pricing"]]


def test_heading_only_chunks_keep_origin() -> None:
    origin = DocumentOrigin(filename="doc.pdf", mimetype="application/pdf", binary_hash=42)
    doc = DoclingDocument(name="headings", origin=origin)
    doc.add_heading(text="Empty", level=1)
    doc.add_heading(text="Full", level=1)
    doc.add_text(label=DocItemLabel.TEXT, text="Body.")
    doc.add_heading(text="Trailing", level=1)

    chunks = [DocChunk.model_validate(chunk) for chunk in HierarchicalChunker(always_emit_headings=True).chunk(doc)]
    assert [chunk.text for chunk in chunks] == ["", "Body.", ""]
    assert [chunk.meta.origin for chunk in chunks] == [origin, origin, origin]


@pytest.mark.parametrize("kind", ["table", "picture"])
@pytest.mark.parametrize(
    ("caption", "expected"),
    [
        ("Table 1: results", "Table 1: results"),
        ("Table <bold>1</bold>: results", "Table **1**: results"),
        ("Table <formula>x</formula>: results", "Table $x$: results"),
    ],
)
def test_chunk_caption_stays_with_owner(kind: str, caption: str, expected: str, tmp_path: Path) -> None:
    table_body = "<fcel/>A<fcel/>B<nl/><fcel/>1<fcel/>2<nl/>" if kind == "table" else ""
    doc = DocLangDocDeserializer().deserialize_str(
        f'<doclang version="0.7"><{kind}><caption>{caption}</caption>{table_body}</{kind}></doclang>'
    )
    for cycle in range(2):
        owner = doc.tables[0] if kind == "table" else doc.pictures[0]
        caption_item = owner.captions[0].resolve(doc)
        chunks = [DocChunk.model_validate(chunk) for chunk in HierarchicalChunker().chunk(doc)]
        assert len(chunks) == 1
        chunk = chunks[0]
        assert chunk.text.count(expected) == 1
        if kind == "table":
            assert chunk.text == expected + "\n\nA, 1 = B. 1, 1 = 2"
        else:
            assert chunk.text == expected
        refs = {item.self_ref for item in chunk.meta.doc_items}
        assert caption_item.self_ref in refs
        if kind == "table":
            assert owner.self_ref in refs
        assert {item.self_ref for item, _ in doc.iterate_items(root=caption_item) if isinstance(item, TextItem)} <= refs
        archive = tmp_path / f"caption-chunk-{cycle}.dclx"
        doc.save_as_doclang_archive(archive)
        doc = DoclingDocument.load_from_doclang_archive(archive)


def test_chunk_satellite_check_keeps_unrelated_inline_text() -> None:
    doc = DocLangDocDeserializer().deserialize_str(
        '<doclang version="0.7"><text>Before <bold>body</bold></text>'
        "<table><caption>Table <bold>1</bold>: results</caption><fcel/>A<nl/></table>"
        "<text>After</text></doclang>"
    )
    chunks = [DocChunk.model_validate(chunk) for chunk in HierarchicalChunker().chunk(doc)]
    assert [chunk.text for chunk in chunks] == ["Before **body**", "Table **1**: results\n\nA", "After"]
    assert doc.tables[0].self_ref in {item.self_ref for item in chunks[1].meta.doc_items}


def test_chunk_custom_serializer():
    with open("tests/data/chunker/0_inp_dl_doc.json", encoding="utf-8") as f:
        data_json = f.read()
    dl_doc = DoclingDocument.model_validate_json(data_json)

    class MySerializerProvider(ChunkingSerializerProvider):
        def get_serializer(self, doc: DoclingDocument):
            return ChunkingDocSerializer(
                doc=doc,
                table_serializer=MarkdownTableSerializer(),
            )

    chunker = HierarchicalChunker(
        merge_list_items=True,
        serializer_provider=MySerializerProvider(),
    )

    chunks = chunker.chunk(dl_doc=dl_doc)
    act_data = dict(root=[DocChunk.model_validate(n).export_json_dict() for n in chunks])
    assert_or_generate_json_ground_truth(act_data, "tests/data/chunker/0b_out_chunks.json")


def test_traverse_pictures():
    """Test that traverse_pictures parameter works correctly with HierarchicalChunker."""
    # Load a document that has TextItem children of PictureItem
    INPUT_FILE = "tests/data/doc/concatenated.json"
    dl_doc = DoclingDocument.load_from_json(Path(INPUT_FILE))

    # Verify the document has non-caption TextItem children of PictureItem
    has_non_caption_text_in_picture = False
    for item, _ in dl_doc.iterate_items(with_groups=True, traverse_pictures=True):
        if isinstance(item, TextItem) and item.parent:
            parent = item.parent.resolve(dl_doc)
            if isinstance(parent, PictureItem) and item.label != DocItemLabel.CAPTION:
                has_non_caption_text_in_picture = True
                break

    assert has_non_caption_text_in_picture, "Test document should have non-caption TextItem children of PictureItem"

    # Test 1: Default behavior (traverse_pictures=False)
    # Only caption TextItems should be included
    chunker_default = HierarchicalChunker()
    chunks_default = list(chunker_default.chunk(dl_doc=dl_doc))

    caption_count_default = 0
    non_caption_count_default = 0
    for chunk in chunks_default:
        for doc_item in chunk.meta.doc_items:
            if isinstance(doc_item, TextItem) and doc_item.parent:
                parent = doc_item.parent.resolve(dl_doc)
                if isinstance(parent, PictureItem):
                    if doc_item.label == DocItemLabel.CAPTION:
                        caption_count_default += 1
                    else:
                        non_caption_count_default += 1

    # Test 2: With traverse_pictures=True
    # Both caption and non-caption TextItems should be included
    class TraversePicturesSerializerProvider(ChunkingSerializerProvider):
        def get_serializer(self, doc):
            params = MarkdownParams(traverse_pictures=True)
            return ChunkingDocSerializer(doc=doc, params=params)

    chunker_traverse = HierarchicalChunker(
        serializer_provider=TraversePicturesSerializerProvider(),
    )
    chunks_traverse = list(chunker_traverse.chunk(dl_doc=dl_doc))

    caption_count_traverse = 0
    non_caption_count_traverse = 0
    for chunk in chunks_traverse:
        for doc_item in chunk.meta.doc_items:
            if isinstance(doc_item, TextItem) and doc_item.parent:
                parent = doc_item.parent.resolve(dl_doc)
                if isinstance(parent, PictureItem):
                    if doc_item.label == DocItemLabel.CAPTION:
                        caption_count_traverse += 1
                    else:
                        non_caption_count_traverse += 1

    assert non_caption_count_default == 0, (
        f"With traverse_pictures=False (default), non-caption TextItems that are "
        f"children of PictureItems should NOT be included. Found {non_caption_count_default}"
    )

    assert caption_count_default > 0, "Caption TextItems should be included even with traverse_pictures=False"

    assert non_caption_count_traverse > 0, (
        f"With traverse_pictures=True, non-caption TextItems that are children of "
        f"PictureItems should be included. Found {non_caption_count_traverse}"
    )

    assert caption_count_traverse >= caption_count_default, (
        f"Caption count should not decrease with traverse_pictures=True. "
        f"Got {caption_count_traverse} vs {caption_count_default}"
    )

    total_items_default = sum(len(chunk.meta.doc_items) for chunk in chunks_default)
    total_items_traverse = sum(len(chunk.meta.doc_items) for chunk in chunks_traverse)
    assert total_items_traverse > total_items_default, (
        f"With traverse_pictures=True, more doc_items should be included in chunks. "
        f"Got {total_items_traverse} vs {total_items_default}"
    )


def test_chunk_multiple_content_layers(doc_with_layers: DoclingDocument):
    """Test that chunking can include multiple content layers in the output."""

    default_chunker = HierarchicalChunker()
    default_text = "\n".join(chunk.text for chunk in default_chunker.chunk(dl_doc=doc_with_layers))

    assert "Main body content" in default_text
    assert "Page Header" not in default_text
    assert "Page Footer" not in default_text

    class MultiLayerSerializerProvider(ChunkingSerializerProvider):
        def get_serializer(self, doc: DoclingDocument):
            params = MarkdownParams(layers={ContentLayer.BODY, ContentLayer.FURNITURE})
            return ChunkingDocSerializer(doc=doc, params=params)

    multilayer_chunker = HierarchicalChunker(
        serializer_provider=MultiLayerSerializerProvider(),
    )
    multilayer_chunks = list(multilayer_chunker.chunk(dl_doc=doc_with_layers))
    multilayer_text = "\n".join(chunk.text for chunk in multilayer_chunks)

    assert "Main body content" in multilayer_text
    assert "Page Header" in multilayer_text
    assert "Page Footer" in multilayer_text

    act_data = dict(root=[DocChunk.model_validate(chunk).export_json_dict() for chunk in multilayer_chunks])
    assert_or_generate_json_ground_truth(
        act_data,
        "tests/data/chunker/0f_out_chunks_multilayer.json",
    )


def test_triplet_table_serializer_single_column():
    """Test TripletTableSerializer with a single-column table."""
    # Create a document with a single-column table
    doc = DoclingDocument(name="test_single_column")
    table_data = TableData(num_cols=1)
    table_data.add_row(["Country"])  # Header row
    table_data.add_row(["Italy"])
    table_data.add_row(["Canada"])
    table_data.add_row(["Switzerland"])
    doc.add_table(data=table_data)

    serializer = ChunkingDocSerializer(doc=doc)
    table_serializer = TripletTableSerializer()
    table_item = next(iter(doc.iterate_items()))[0]

    result = table_serializer.serialize(
        item=table_item,
        doc_serializer=serializer,
        doc=doc,
    )

    expected = "Country = Italy. Country = Canada. Country = Switzerland"
    assert result.text == expected, f"Expected '{expected}', got '{result.text}'"


def test_triplet_table_serializer_handles_empty_table_output():
    """TripletTableSerializer must produce text and isolate `visited` for tables
    whose triplet form is empty.

    Covers:
    - header-only multi-column table emits the header row as text
    - single-row single-column header-only table emits its cell text
    - HierarchicalChunker emits chunks for a doc with a header-only table
    - single-cell RichTableCell table falls back to the referenced text
    - empty-text table does not consume its child refs via the shared visited set
    - HierarchicalChunker returns the referenced text as a chunk for rich-table layouts
    """
    header_only_doc = DoclingDocument(name="header_only")
    header_only_data = TableData(num_cols=3)
    header_only_data.add_row(["Name", "Age", "City"])
    for cell in header_only_data.table_cells:
        cell.column_header = True
    header_only_doc.add_table(data=header_only_data)

    serializer = ChunkingDocSerializer(doc=header_only_doc)
    table_serializer = TripletTableSerializer()
    header_only_table = next(iter(header_only_doc.iterate_items()))[0]
    header_only_result = table_serializer.serialize(
        item=header_only_table,
        doc_serializer=serializer,
        doc=header_only_doc,
    )
    assert header_only_result.text
    assert "Name" in header_only_result.text
    assert "Age" in header_only_result.text
    assert "City" in header_only_result.text
    assert "None" not in header_only_result.text

    single_col_doc = DoclingDocument(name="single_row_single_col")
    single_col_data = TableData(num_cols=1)
    single_col_data.add_row(["Total"])
    for cell in single_col_data.table_cells:
        cell.column_header = True
    single_col_doc.add_table(data=single_col_data)
    single_col_serializer = ChunkingDocSerializer(doc=single_col_doc)
    single_col_table = next(iter(single_col_doc.iterate_items()))[0]
    single_col_result = table_serializer.serialize(
        item=single_col_table,
        doc_serializer=single_col_serializer,
        doc=single_col_doc,
    )
    assert single_col_result.text == "Total"

    chunker_doc = DoclingDocument(name="chunker_header_only")
    chunker_doc.add_text(label=DocItemLabel.PARAGRAPH, text="Introduction paragraph.")
    chunker_table_data = TableData(num_cols=2)
    chunker_table_data.add_row(["Field", "Value"])
    for cell in chunker_table_data.table_cells:
        cell.column_header = True
    chunker_doc.add_table(data=chunker_table_data)
    chunker_doc.add_text(label=DocItemLabel.PARAGRAPH, text="Conclusion paragraph.")
    chunks = list(HierarchicalChunker().chunk(dl_doc=chunker_doc))
    assert len(chunks) > 0
    all_text = " ".join(c.text for c in chunks)
    assert "Introduction" in all_text
    assert "Conclusion" in all_text

    rich_doc = build_single_cell_rich_table_doc("Important body text inside layout table")
    rich_serializer = ChunkingSerializerProvider().get_serializer(rich_doc)
    visited: set[str] = set()
    rich_result = rich_serializer.serialize(item=rich_doc.tables[0], visited=visited)
    assert rich_result.text == "Important body text inside layout table"
    assert visited == {
        rich_doc.tables[0].self_ref,
        rich_doc.groups[0].self_ref,
        rich_doc.texts[0].self_ref,
    }

    empty_rich_doc = build_single_cell_rich_table_doc("")
    empty_rich_serializer = ChunkingSerializerProvider().get_serializer(empty_rich_doc)
    empty_visited: set[str] = set()
    empty_rich_result = empty_rich_serializer.serialize(item=empty_rich_doc.tables[0], visited=empty_visited)
    assert empty_rich_result.text == ""
    assert empty_visited == {empty_rich_doc.tables[0].self_ref}

    rich_chunks = list(HierarchicalChunker().chunk(dl_doc=rich_doc))
    assert len(rich_chunks) == 1
    assert rich_chunks[0].text == "Important body text inside layout table"
    assert [item.self_ref for item in rich_chunks[0].meta.doc_items] == [rich_doc.tables[0].self_ref]


def test_chunk_table_keeps_footnotes():
    """Table, picture and code footnotes reach the chunk text once, after the item (#496)."""
    doc = DoclingDocument(name="t")
    table_data = TableData(num_cols=1)
    table_data.add_row(["Country"])
    table_data.add_row(["Italy"])
    table = doc.add_table(data=table_data)
    table.footnotes.append(doc.add_text(label=DocItemLabel.FOOTNOTE, text="Country footnote").get_ref())
    doc.add_picture().footnotes.append(doc.add_text(label=DocItemLabel.FOOTNOTE, text="Picture footnote").get_ref())
    doc.add_code(text="x = 1").footnotes.append(
        doc.add_text(label=DocItemLabel.FOOTNOTE, text="Code footnote").get_ref()
    )

    chunks = list(HierarchicalChunker().chunk(dl_doc=doc))
    assert [c.text for c in chunks] == [
        "Country = Italy\n\nCountry footnote",
        "Picture footnote",
        "```\nx = 1\n```\n\nCode footnote",
    ]


def test_chunk_table_footnotes_496():
    """Real conversion of the PDF from #496: the table chunk ends with its two footnotes."""
    dl_doc = DoclingDocument.load_from_json("tests/data/doc/table_footnotes_496.json")
    chunks = HierarchicalChunker().chunk(dl_doc=dl_doc)
    act_data = dict(root=[DocChunk.model_validate(n).export_json_dict() for n in chunks])
    assert_or_generate_json_ground_truth(act_data, "tests/data/chunker/table_footnotes_496_out_chunks.json")


def test_chunk_rich_table_custom_serializer(rich_table_doc: DoclingDocument):
    doc = rich_table_doc

    class MySerializerProvider(ChunkingSerializerProvider):
        def get_serializer(self, doc: DoclingDocument):
            return HTMLDocSerializer(
                doc=doc,
                table_serializer=TripletTableSerializer(),
            )

    chunker = HierarchicalChunker(
        merge_list_items=True,
        serializer_provider=MySerializerProvider(),
    )

    chunks = chunker.chunk(dl_doc=doc)
    act_data = dict(root=[DocChunk.model_validate(n).export_json_dict() for n in chunks])

    assert_or_generate_json_ground_truth(act_data, "tests/data/chunker/0c_out_chunks.json")


def test_contextualize_excludes_fields_when_alias_differs_from_attribute_name():
    """contextualize() must not leak excluded fields even when alias != attribute name.

    This guards against the assumption that excluded_embed entries are Python
    attribute names. model_dump(exclude=...) requires attribute names; if a
    subclass uses an alias that differs, the raw alias would be silently ignored
    and the field would appear in the embedding context.
    """

    class AliasedMeta(BaseMeta):
        visible: str = Field(default="keep me", alias="visibleAlias")
        hidden: str = Field(default="drop me", alias="hiddenAlias")
        excluded_embed: ClassVar[list[str]] = ["hiddenAlias"]

    class AliasedChunk(BaseChunk):
        meta: AliasedMeta

    class _ConcreteChunker(BaseChunker):
        def chunk(self, dl_doc, **kwargs):
            return iter([])

    chunk = AliasedChunk(text="body", meta=AliasedMeta())
    result = _ConcreteChunker().contextualize(chunk)

    assert "drop me" not in result
    assert "keep me" in result
    assert "body" in result
