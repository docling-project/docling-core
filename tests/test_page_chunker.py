# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

"""Tests for page-based chunking and source attribution."""

from pathlib import Path

import pytest

from docling_core.transforms.chunker.hierarchical_chunker import DocChunk
from docling_core.transforms.chunker.page_chunker import PageChunker
from docling_core.types.doc import BoundingBox, DocItemLabel, DocumentOrigin, ProvenanceItem, Size
from docling_core.types.doc.document import DoclingDocument

from .test_utils import assert_or_generate_json_ground_truth


def test_page_chunks():
    src = Path("./tests/data/doc/cross_page_lists.json")
    doc = DoclingDocument.load_from_json(src)

    chunker = PageChunker()

    chunk_iter = chunker.chunk(dl_doc=doc)
    chunks = list(chunk_iter)
    act_data = dict(root=[DocChunk.model_validate(n).export_json_dict() for n in chunks])
    assert_or_generate_json_ground_truth(
        act_data,
        src.parent / f"{src.stem}_chunks.json",
    )


@pytest.mark.parametrize("with_pages", [False, True])
def test_empty_document_has_no_page_chunks(with_pages: bool):
    doc = DoclingDocument(name="empty")
    if with_pages:
        doc.add_page(page_no=1, size=Size(width=600, height=800))

    assert list(PageChunker().chunk(doc)) == []


def test_document_without_pages_is_one_chunk_with_all_source_items():
    doc = DoclingDocument(name="unpaginated")
    first = doc.add_text(label=DocItemLabel.TEXT, text="First paragraph.")
    second = doc.add_text(label=DocItemLabel.TEXT, text="Second paragraph.")

    chunks = list(PageChunker().chunk(doc))

    assert len(chunks) == 1
    assert chunks[0].text == "First paragraph.\n\nSecond paragraph."
    assert [item.self_ref for item in chunks[0].meta.doc_items] == [first.self_ref, second.self_ref]


def test_page_chunks_are_sorted_and_skip_empty_pages():
    doc = DoclingDocument(name="sparse_pages")
    for page_no in (7, 2, 11, 4):
        doc.add_page(page_no=page_no, size=Size(width=600, height=800))
    items = {}
    for page_no, text in ((7, "Later page."), (2, "Earlier page.")):
        items[page_no] = doc.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            prov=ProvenanceItem(
                page_no=page_no,
                bbox=BoundingBox(l=10, t=20, r=500, b=40),
                charspan=(0, len(text)),
            ),
        )

    chunks = list(PageChunker().chunk(doc))

    assert [chunk.text for chunk in chunks] == ["Earlier page.", "Later page."]
    for chunk, page_no in zip(chunks, (2, 7)):
        assert [item.self_ref for item in chunk.meta.doc_items] == [items[page_no].self_ref]
        assert {prov.page_no for item in chunk.meta.doc_items for prov in item.prov} == {page_no}


def test_identical_page_text_keeps_distinct_source_items_and_locations():
    doc = DoclingDocument(name="repeated_text")
    text = "The result was 0.050."
    items = []
    for page_no in (1, 2):
        doc.add_page(page_no=page_no, size=Size(width=600, height=800))
        items.append(
            doc.add_text(
                label=DocItemLabel.TEXT,
                text=text,
                prov=ProvenanceItem(
                    page_no=page_no,
                    bbox=BoundingBox(l=10, t=20 * page_no, r=500, b=20 * page_no + 10),
                    charspan=(0, len(text)),
                ),
            )
        )

    chunks = list(PageChunker().chunk(doc))

    assert [chunk.text for chunk in chunks] == [text, text]
    for chunk, source_item in zip(chunks, items):
        assert len(chunk.meta.doc_items) == 1
        chunk_item = chunk.meta.doc_items[0]
        assert chunk_item.self_ref == source_item.self_ref
        assert chunk_item.prov == source_item.prov


@pytest.mark.parametrize("with_pages", [False, True])
def test_page_chunks_preserve_document_origin(with_pages: bool):
    origin = DocumentOrigin(filename="report.pdf", mimetype="application/pdf", binary_hash=42)
    doc = DoclingDocument(name="source_document", origin=origin)
    for page_no, text in ((1, "First paragraph."), (2, "Second paragraph.")):
        prov = None
        if with_pages:
            doc.add_page(page_no=page_no, size=Size(width=600, height=800))
            prov = ProvenanceItem(
                page_no=page_no,
                bbox=BoundingBox(l=10, t=20, r=500, b=40),
                charspan=(0, len(text)),
            )
        doc.add_text(label=DocItemLabel.TEXT, text=text, prov=prov)

    chunks = list(PageChunker().chunk(doc))

    assert len(chunks) == (2 if with_pages else 1)
    assert all(chunk.meta.origin == origin for chunk in chunks)
