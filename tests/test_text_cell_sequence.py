import copy
import json
from collections.abc import Iterable

import pytest
from pydantic import TypeAdapter, ValidationError

from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import (
    BoundingRectangle,
    PdfPageBoundaryType,
    PdfPageGeometry,
    PdfTextCell,
    SegmentedPage,
    SegmentedPdfPage,
    TextCell,
    TextCellSequence,
    TextCellUnit,
)

PAGE_H = 100.0
CELL_FIELDS = ("char_cells", "word_cells", "textline_cells")


def _cell_dict(i: int) -> dict:
    # a 10 x 10 grid of 8 x 8 cells, bottom-left origin
    l, b = 10.0 * (i % 10), 10.0 * (i // 10)
    rect = BoundingRectangle.from_bounding_box(
        BoundingBox(l=l, b=b, r=l + 8, t=b + 8, coord_origin=CoordOrigin.BOTTOMLEFT)
    )
    return {
        "index": i,
        "rect": rect.model_dump(),
        "text": f"w{i}",
        "orig": f"w{i}",
        "rendering_mode": 0,
        "widget": False,
        "font_key": "F1",
        "font_name": "Helvetica",
    }


DICTS = [_cell_dict(i) for i in range(100)]


class CountingCells(TextCellSequence):
    """Builds a cell from its raw data on each access and counts the cells built."""

    def __init__(self, dicts: list[dict]):
        self.dicts = dicts
        self.built = 0

    def __len__(self) -> int:
        return len(self.dicts)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        d = self.dicts[i]
        self.built += 1
        return PdfTextCell.model_validate(d)


class ColumnCells(CountingCells):
    """Answers box queries from the raw x range only, so it returns a superset (whole columns)."""

    def indices_in_bbox(self, bbox: BoundingBox, page_height: float) -> Iterable[int]:
        for i, d in enumerate(self.dicts):
            x0, x1 = d["rect"]["r_x0"], d["rect"]["r_x2"]
            if x0 < bbox.r and bbox.l < x1:
                yield i


class BoxCells(CountingCells):
    """Answers box queries from the raw x and y ranges, in bottom-left origin like the raw data."""

    def indices_in_bbox(self, bbox: BoundingBox, page_height: float) -> Iterable[int]:
        if bbox.coord_origin == CoordOrigin.TOPLEFT:
            bbox = bbox.to_bottom_left_origin(page_height)
        for i, d in enumerate(self.dicts):
            r = d["rect"]
            if r["r_x0"] < bbox.r and bbox.l < r["r_x2"] and r["r_y0"] < bbox.t and bbox.b < r["r_y2"]:
                yield i


class ListCells(TextCellSequence):
    """A sequence over given cell objects."""

    def __init__(self, cells: list):
        self.cells = cells

    def __len__(self) -> int:
        return len(self.cells)

    def __getitem__(self, i):
        return self.cells[i]


def _geometry() -> PdfPageGeometry:
    box = BoundingBox(l=0, b=0, r=100, t=PAGE_H, coord_origin=CoordOrigin.BOTTOMLEFT)
    return PdfPageGeometry(
        angle=0,
        rect=BoundingRectangle.from_bounding_box(box),
        boundary_type=PdfPageBoundaryType.CROP_BOX,
        art_bbox=box,
        bleed_bbox=box,
        crop_bbox=box,
        media_bbox=box,
        trim_bbox=box,
    )


def _pages(seq_cls=CountingCells) -> tuple[SegmentedPdfPage, SegmentedPdfPage]:
    """The same page built from sequences and from plain lists of dicts."""
    seq_page = SegmentedPdfPage(dimension=_geometry(), **{f: seq_cls(DICTS) for f in CELL_FIELDS})
    list_page = SegmentedPdfPage(dimension=_geometry(), **{f: list(DICTS) for f in CELL_FIELDS})
    return seq_page, list_page


def _built(page: SegmentedPdfPage) -> int:
    return sum(getattr(page, f).built for f in CELL_FIELDS)


def test_validation_builds_no_cell():
    seq_page, _ = _pages()
    for f in CELL_FIELDS:
        assert isinstance(getattr(seq_page, f), CountingCells)
    assert _built(seq_page) == 0
    assert seq_page.has_chars and seq_page.has_words and seq_page.has_lines

    base = SegmentedPage(dimension=_geometry(), word_cells=CountingCells(DICTS))
    assert isinstance(base.word_cells, CountingCells)
    assert base.word_cells.built == 0
    assert base.has_words and not base.has_chars


def test_dump_equals_list_page():
    seq_page, list_page = _pages()
    assert seq_page.model_dump() == list_page.model_dump()
    assert seq_page.model_dump(mode="json") == list_page.model_dump(mode="json")
    assert seq_page.model_dump_json() == list_page.model_dump_json()
    assert seq_page.export_to_dict() == list_page.export_to_dict()
    assert seq_page == list_page
    assert SegmentedPdfPage.model_validate_json(seq_page.model_dump_json()) == list_page


@pytest.mark.parametrize("seq_cls", [CountingCells, ColumnCells, BoxCells])
@pytest.mark.parametrize("origin", [CoordOrigin.BOTTOMLEFT, CoordOrigin.TOPLEFT])
@pytest.mark.parametrize("ios", [0.8, 0.0, -1.0])
def test_get_cells_in_bbox(seq_cls, origin, ios):
    seq_page, list_page = _pages(seq_cls)
    # overlaps columns 1-4 and rows 2-4 (bottom-left); the edge cells only partly
    bbox = BoundingBox(l=15, b=25, r=45, t=55, coord_origin=CoordOrigin.BOTTOMLEFT)
    if origin == CoordOrigin.TOPLEFT:
        bbox = bbox.to_top_left_origin(PAGE_H)

    got = seq_page.get_cells_in_bbox(TextCellUnit.WORD, bbox, ios=ios)
    assert got == list_page.get_cells_in_bbox(TextCellUnit.WORD, bbox, ios=ios)
    assert len(got) == {0.8: 4, 0.0: 16, -1.0: len(DICTS)}[ios]

    built = seq_page.word_cells.built
    if seq_cls is CountingCells or ios < 0:
        assert built == len(DICTS)  # default indices: all cells; ios < 0 ignores the sequence's query
    elif seq_cls is ColumnCells:
        assert built == 4 * 10  # the 4 overlapping columns, not the whole page
    else:
        assert built == 4 * 4  # the overlapping cells only
    assert seq_page.char_cells.built == seq_page.textline_cells.built == 0


def test_copies():
    seq_page, list_page = _pages()
    for cp in (copy.deepcopy(seq_page), seq_page.model_copy(deep=True), seq_page.model_copy()):
        assert cp == list_page
        assert cp.model_dump_json() == list_page.model_dump_json()
    deep = seq_page.model_copy(deep=True)
    assert isinstance(deep.word_cells, CountingCells)
    assert deep.word_cells is not seq_page.word_cells


def test_plain_lists_unchanged():
    _, list_page = _pages()
    for f in CELL_FIELDS:
        cells = getattr(list_page, f)
        assert type(cells) is list
        assert all(type(c) is PdfTextCell for c in cells)
    assert json.loads(list_page.model_dump_json())["word_cells"] == [
        PdfTextCell.model_validate(d).model_dump(mode="json") for d in DICTS
    ]

    cells = [PdfTextCell.model_validate(d) for d in DICTS[:3]]
    page = SegmentedPdfPage(dimension=_geometry(), char_cells=[], word_cells=tuple(cells), textline_cells=[])
    assert type(page.word_cells) is list
    assert page.word_cells == cells
    assert not page.has_chars and page.has_words

    with pytest.raises(ValidationError):
        SegmentedPdfPage(dimension=_geometry(), char_cells=[], word_cells=[{"text": "x"}], textline_cells=[])
    with pytest.raises(ValidationError):
        SegmentedPdfPage(dimension=_geometry(), char_cells=[], word_cells="not cells", textline_cells=[])


@pytest.mark.parametrize("model", [SegmentedPage, SegmentedPdfPage])
@pytest.mark.parametrize("mode", ["validation", "serialization"])
def test_json_schema_unchanged(model, mode):
    schema = model.model_json_schema(mode=mode)
    assert "TextCellSequence" not in json.dumps(schema)
    item = (
        {"$ref": "#/$defs/TextCell"}
        if model is SegmentedPage
        else {"anyOf": [{"$ref": "#/$defs/PdfTextCell"}, {"$ref": "#/$defs/TextCell"}]}
    )
    for f in CELL_FIELDS:
        prop = schema["properties"][f]
        assert prop["type"] == "array"
        assert prop["items"] == item
        if model is SegmentedPage:
            assert prop["default"] == []
            assert prop["description"].startswith("Text cells at ")


class NotedCell(PdfTextCell):
    note: str = "extra"


@pytest.mark.parametrize(
    "model, list_type, cell_cls",
    [
        (SegmentedPage, list[TextCell], PdfTextCell),  # a subclass of the declared item type
        (SegmentedPdfPage, list[PdfTextCell | TextCell], NotedCell),  # a subclass with an extra field
    ],
)
@pytest.mark.parametrize("as_seq", [False, True])
def test_cells_dump_by_declared_type(model, list_type, cell_cls, as_seq):
    cells = [cell_cls.model_validate(d) for d in DICTS[:3]]
    page = model(
        dimension=_geometry(), char_cells=[], word_cells=ListCells(cells) if as_seq else cells, textline_cells=[]
    )
    declared = TypeAdapter(list_type)  # serializes as the plain list field did before sequences were accepted
    for kwargs in ({}, {"mode": "json"}, {"round_trip": True}, {"exclude": {0: {"text"}}}, {"include": {1: {"text"}}}):
        expected = declared.dump_python(cells, **kwargs)
        sub = {k: v for k, v in kwargs.items() if k not in ("include", "exclude")}
        sub.update({k: {"word_cells": v} for k, v in kwargs.items() if k in ("include", "exclude")})
        assert page.model_dump(**sub)["word_cells"] == expected
    assert json.loads(page.model_dump_json())["word_cells"] == declared.dump_python(cells, mode="json")

    word = page.model_dump()["word_cells"][0]
    assert set(word) == set((TextCell if model is SegmentedPage else PdfTextCell).model_fields)
