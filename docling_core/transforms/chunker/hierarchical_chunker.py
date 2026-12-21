"""Chunker implementation leveraging the document structure."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from itertools import groupby
from typing import Annotated, Any, NamedTuple, Optional, Union

from pydantic import ConfigDict, Field
from typing_extensions import override

from docling_core.transforms.chunker import BaseChunk, BaseChunker
from docling_core.transforms.chunker.code_chunking.base_code_chunking_strategy import (
    BaseCodeChunkingStrategy,
)
from docling_core.transforms.chunker.doc_chunk import DocChunk, DocMeta
from docling_core.transforms.serializer.base import (
    BaseDocSerializer,
    BaseSerializerProvider,
    BaseTableSerializer,
    SerializationResult,
)
from docling_core.transforms.serializer.common import DocSerializer, create_ser_result, get_inline_content_group
from docling_core.transforms.serializer.markdown import (
    HEADER_ROW_SEPARATOR,
    MarkdownDocSerializer,
    MarkdownParams,
)
from docling_core.types import DoclingDocument as DLDocument
from docling_core.types.doc.base import ImageRefMode
from docling_core.types.doc.document import (
    CodeItem,
    DocItem,
    DoclingDocument,
    FormulaItem,
    InlineGroup,
    LevelNumber,
    ListGroup,
    NodeItem,
    RichTableCell,
    SectionHeaderItem,
    TableCell,
    TableItem,
    TitleItem,
)

_logger = logging.getLogger(__name__)

_MAX_NESTED_TABLE_DEPTH = 3
"""Deepest level, counting the outer table as 0, at which a table held by a rich cell still yields triplets."""

_Anchor = tuple[int, int]
"""The ``(start_row_offset_idx, start_col_offset_idx)`` position that identifies a table cell."""


def _get_heading_content(heading: TitleItem | SectionHeaderItem, doc: DoclingDocument) -> NodeItem | None:
    """Return the node that holds the content of a heading with empty text.

    Args:
        heading: The title or section header to inspect.
        doc: The document used to resolve the heading's children.

    Returns:
        The leading inline group, or the sole formula or code child, or `None` if the
        heading has no such content node.
    """
    if (group := get_inline_content_group(heading, doc)) is not None:
        return group
    if len(heading.children) == 1:
        only_child = heading.children[0].resolve(doc)
        if isinstance(only_child, FormulaItem | CodeItem):
            return only_child
    return None


def _get_anchor(cell: TableCell) -> _Anchor:
    """Return the position that identifies a cell, however many grid positions it covers.

    Args:
        cell: The table cell.

    Returns:
        The row and column offsets at which the cell starts.
    """
    return cell.start_row_offset_idx, cell.start_col_offset_idx


class _TableText(NamedTuple):
    """The triplet serialization of the cells of a table.

    Attributes:
        triplets: The triplets of the body cells.
        fallback: The text standing for the table when it yields no triplets: the single-cell text,
            the header text, or the flattened text.
        flat: The non-empty texts of the distinct cells joined with ``". "``.
    """

    triplets: list[str]
    fallback: str
    flat: str

    @property
    def text(self) -> str:
        """The triplets joined with ``". "``, or the fallback text when there are none."""
        return ". ".join(self.triplets) if self.triplets else self.fallback


class TripletTableSerializer(BaseTableSerializer):
    """Table serializer that states every body cell as a ``row, column = value`` triplet.

    The labels are read from ``item.data.grid`` and the flags of its cells, and are never guessed from
    the position of a cell:

    - The column header block is the leading run of rows holding ``column_header`` cells, as counted by
      ``TableData._count_column_header_rows``; flagged cells below it are ordinary values. A column is
      labelled by the texts of its header cells, top to bottom, and a header cell spanning several
      columns labels each of them.
    - A row is labelled by the texts of its ``row_header`` cells, whichever columns they are in.
    - ``" - "`` only joins the texts of a stacked header, made of several header cells for the same
      column or row, so ``native backend`` above ``TTS`` reads ``native backend - TTS``.
    - A column or row without such texts is labelled ``col_{j}`` or ``row_{i}``, where ``i`` and ``j``
      are the zero-based indices in ``item.data.grid``, header rows included. A table without flags is
      therefore serialized as ``row_0, col_0 = a. row_0, col_1 = b. ...``. This strict positional form
      is intentionally verbose: producers wanting the compact form set the header flags.
    - A ``row_section`` cell sets the section of its body row and of the following rows, up to the next
      section row, and their labels read ``section, row label``. An empty section cell clears it.

    Header cells, section cells, empty cells and the repetitions of a spanning cell are not values, and
    the triplets are joined with ``". "``. A rich cell holding a nested table is serialized with the same
    rules, and each inner triplet is prefixed with the labels of that cell, as in
    ``row_3, col_1 -> row_0, col_0 = value``; ``->`` serves no other purpose. When the nested table
    yields no triplets, or is nested deeper than ``_MAX_NESTED_TABLE_DEPTH``, its plain text is an
    ordinary value instead. A nested table used as a label contributes its flattened text.

    Some tables yield no triplets:

    - A table made of a single distinct cell is serialized as the content of that cell, as plain text.
    - A table made only of header rows is serialized as its column headers joined with ``". "``.
    - Otherwise, for instance when every body cell is a row header, the non-empty cell texts are
      flattened (see ``_flatten_table_text``).

    Captions come before the table text and footnotes after it, separated by blank lines.
    """

    @staticmethod
    def _flatten_table_text(texts: Iterable[str]) -> str:
        """Turn a table that yields no triplets into plain text.

        For example, the cell texts of ``[["A", ""], ["B", "C"]]`` become ``A. B. C``.

        Args:
            texts: The resolved texts of the distinct cells, in row-major order.

        Returns:
            The non-empty texts joined with ``". "``.
        """
        return ". ".join(text for text in texts if text)

    @staticmethod
    def _get_distinct_cells(grid: list[list[TableCell]]) -> dict[_Anchor, TableCell]:
        """Collect the distinct cells of a grid, which repeats a spanning cell at every position it covers.

        Args:
            grid: The table grid, or some of its rows.

        Returns:
            The cells by anchor, in row-major order of first occurrence; when several cells share an
            anchor, the first one wins.
        """
        cells: dict[_Anchor, TableCell] = {}
        for row in grid:
            for cell in row:
                cells.setdefault(_get_anchor(cell), cell)
        return cells

    def _resolve_cells(
        self,
        cells: dict[_Anchor, TableCell],
        *,
        doc: DoclingDocument,
        doc_serializer: BaseDocSerializer,
        nesting_depth: int,
        **kwargs: Any,
    ) -> tuple[dict[_Anchor, str], dict[_Anchor, _TableText]]:
        """Resolve the content of the distinct cells of a table, each once.

        Args:
            cells: The distinct cells of the table, by anchor.
            doc: The document holding the table.
            doc_serializer: The serializer of the content of the rich cells, which marks it visited.
            nesting_depth: The nesting level of the table, 0 for the outer table.
            **kwargs: The serialization arguments, including the ``visited`` set to update.

        Returns:
            The stripped text of each cell, where a nested table gives its flattened text, and the
            serialization of each nested table, both by anchor.
        """
        texts: dict[_Anchor, str] = {}
        nested_tables: dict[_Anchor, _TableText] = {}
        for anchor, cell in cells.items():
            if not isinstance(cell, RichTableCell):
                texts[anchor] = cell.text.strip()
            elif isinstance(ref_item := cell.ref.resolve(doc=doc), TableItem):
                nested_tables[anchor] = self._serialize_nested_table(
                    ref_item,
                    doc=doc,
                    doc_serializer=doc_serializer,
                    nesting_depth=nesting_depth + 1,
                    **kwargs,
                )
                texts[anchor] = nested_tables[anchor].flat
            else:
                texts[anchor] = doc_serializer.serialize(item=ref_item, **kwargs).text.strip()
        return texts, nested_tables

    def _serialize_nested_table(
        self,
        item: TableItem,
        *,
        doc: DoclingDocument,
        doc_serializer: BaseDocSerializer,
        nesting_depth: int,
        **kwargs: Any,
    ) -> _TableText:
        """Serialize a table held by a rich cell, and mark it visited.

        Args:
            item: The nested table.
            doc: The document holding the table.
            doc_serializer: The serializer of the content of the rich cells.
            nesting_depth: The nesting level of the table, 1 for a table held by the outer table.
            **kwargs: The serialization arguments, including the ``visited`` set to update.

        Returns:
            The serialization of the table. Past ``_MAX_NESTED_TABLE_DEPTH``, it has no triplets and its
            text flattens the plain ``text`` of the cells, without resolving the rich cells.
        """
        if (visited := kwargs.get("visited")) is not None:
            visited.add(item.self_ref)
        if item.self_ref in doc_serializer.get_excluded_refs(**kwargs):
            return _TableText([], "", "")
        if nesting_depth > _MAX_NESTED_TABLE_DEPTH:
            cells = self._get_distinct_cells(item.data.grid)
            text = self._flatten_table_text(cell.text.strip() for cell in cells.values())
            return _TableText([], text, text)
        return self._serialize_cells(
            item,
            doc=doc,
            doc_serializer=doc_serializer,
            nesting_depth=nesting_depth,
            **kwargs,
        )

    @staticmethod
    def _get_column_headers(
        grid: list[list[TableCell]],
        texts: dict[_Anchor, str],
        num_header_rows: int,
    ) -> list[str]:
        """Join the texts of the header cells of each column.

        Args:
            grid: The table grid, with at least one row.
            texts: The resolved cell texts, by anchor.
            num_header_rows: The number of leading grid rows forming the column header block.

        Returns:
            For each column, the non-empty texts of its header cells, top to bottom, joined with
            ``HEADER_ROW_SEPARATOR``; a header cell spanning several rows counts once.
        """
        headers: list[str] = []
        for j in range(len(grid[0])):
            anchors = dict.fromkeys(_get_anchor(grid[i][j]) for i in range(num_header_rows))
            headers.append(HEADER_ROW_SEPARATOR.join(text for anchor in anchors if (text := texts[anchor])))
        return headers

    def _get_labels(
        self,
        grid: list[list[TableCell]],
        texts: dict[_Anchor, str],
        num_header_rows: int,
    ) -> tuple[list[str], list[str]]:
        """Build the labels of the columns and rows of a table from the flags of its cells.

        Args:
            grid: The table grid, with at least one row.
            texts: The resolved cell texts, by anchor.
            num_header_rows: The number of leading grid rows forming the column header block.

        Returns:
            The label of each column and the label of each row, indexed like the grid. Columns are
            labelled by their header cells and rows by their ``row_header`` cells, or else ``col_{j}`` and
            ``row_{i}``; the label of a body row is prefixed with its section, if any.
        """
        col_labels = [
            header or f"col_{j}" for j, header in enumerate(self._get_column_headers(grid, texts, num_header_rows))
        ]
        row_labels: list[str] = []
        section = ""
        for i, row in enumerate(grid):
            row_cells = self._get_distinct_cells([row])
            section_texts = [texts[anchor] for anchor, cell in row_cells.items() if cell.row_section and anchor[0] == i]
            if section_texts and i >= num_header_rows:
                section = HEADER_ROW_SEPARATOR.join(text for text in section_texts if text)
            header_texts = [
                texts[anchor] for anchor, cell in row_cells.items() if cell.row_header and not cell.row_section
            ]
            label = HEADER_ROW_SEPARATOR.join(text for text in header_texts if text) or f"row_{i}"
            row_labels.append(f"{section}, {label}" if section else label)
        return col_labels, row_labels

    def _get_triplets(
        self,
        grid: list[list[TableCell]],
        texts: dict[_Anchor, str],
        nested_tables: dict[_Anchor, _TableText],
        num_header_rows: int,
    ) -> list[str]:
        """Build the triplets of the body cells of a table.

        Args:
            grid: The table grid, with at least one row.
            texts: The resolved cell texts, by anchor.
            nested_tables: The serialization of the nested tables, by anchor.
            num_header_rows: The number of leading grid rows forming the column header block.

        Returns:
            In row-major order, ``row, column = value`` for each body cell holding a value, or
            ``row, column -> inner triplet`` for each triplet of a nested table.
        """
        col_labels, row_labels = self._get_labels(grid, texts, num_header_rows)
        triplets: list[str] = []
        seen: set[_Anchor] = set()
        for i in range(num_header_rows, len(grid)):
            for j, cell in enumerate(grid[i]):
                anchor = _get_anchor(cell)
                if anchor in seen or anchor[0] < num_header_rows or cell.row_header or cell.row_section:
                    continue
                seen.add(anchor)
                labels = f"{row_labels[i]}, {col_labels[j]}"
                nested = nested_tables.get(anchor)
                if nested is not None and nested.triplets:
                    triplets.extend(f"{labels} -> {triplet}" for triplet in nested.triplets)
                elif text := nested.fallback if nested is not None else texts[anchor]:
                    triplets.append(f"{labels} = {text}")
        return triplets

    def _serialize_cells(
        self,
        item: TableItem,
        *,
        doc: DoclingDocument,
        doc_serializer: BaseDocSerializer,
        nesting_depth: int,
        **kwargs: Any,
    ) -> _TableText:
        """Serialize the cells of a table, without its captions and footnotes.

        Args:
            item: The table to serialize.
            doc: The document holding the table.
            doc_serializer: The serializer of the content of the rich cells.
            nesting_depth: The nesting level of the table, 0 for the outer table.
            **kwargs: The serialization arguments, including the ``visited`` set to update.

        Returns:
            The serialization of the table.
        """
        if item.data.num_rows <= 0 or item.data.num_cols <= 0:
            return _TableText([], "", "")
        grid = item.data.grid
        cells = self._get_distinct_cells(grid)
        texts, nested_tables = self._resolve_cells(
            cells,
            doc=doc,
            doc_serializer=doc_serializer,
            nesting_depth=nesting_depth,
            **kwargs,
        )
        flat = self._flatten_table_text(texts.values())
        if len(cells) == 1:
            (anchor,) = cells
            return _TableText([], nested_tables[anchor].text if anchor in nested_tables else texts[anchor], flat)
        num_header_rows = item.data._count_column_header_rows(grid=grid)
        if num_header_rows >= len(grid):
            headers = (header for header in self._get_column_headers(grid, texts, num_header_rows) if header)
            return _TableText([], ". ".join(header for header, _ in groupby(headers)), flat)
        return _TableText(self._get_triplets(grid, texts, nested_tables, num_header_rows), flat, flat)

    @override
    def serialize(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        parts: list[SerializationResult] = []
        shared_visited = kwargs.get("visited")

        cap_res = doc_serializer.serialize_captions(
            item=item,
            **kwargs,
        )
        if cap_res.text:
            parts.append(cap_res)

        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            local_kwargs = {**kwargs, "visited": set(shared_visited)} if shared_visited is not None else kwargs
            table_text = self._serialize_cells(
                item,
                doc=doc,
                doc_serializer=doc_serializer,
                nesting_depth=0,
                **local_kwargs,
            ).text

            if table_text:
                if shared_visited is not None:
                    shared_visited.update(local_kwargs["visited"])
                parts.append(create_ser_result(text=table_text, span_source=item))

            ftn_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
            if ftn_res.text:
                parts.append(ftn_res)

        text_res = "\n\n".join([r.text for r in parts])

        return create_ser_result(text=text_res, span_source=parts)


class ChunkingDocSerializer(MarkdownDocSerializer):
    """Doc serializer used for chunking purposes."""

    table_serializer: BaseTableSerializer = TripletTableSerializer()
    params: MarkdownParams = MarkdownParams(
        image_mode=ImageRefMode.PLACEHOLDER,
        image_placeholder="",
        escape_underscores=False,
        escape_html=False,
    )


class ChunkingSerializerProvider(BaseSerializerProvider):
    """Serializer provider used for chunking purposes."""

    @override
    def get_serializer(self, doc: DoclingDocument) -> BaseDocSerializer:
        """Get the associated serializer."""
        return ChunkingDocSerializer(doc=doc)


class HierarchicalChunker(BaseChunker):
    r"""Chunker implementation leveraging the document layout.

    Args:
        merge_list_items (bool): Whether to merge successive list items.
            Defaults to True.
        delim (str): Delimiter to use for merging text. Defaults to "\n".
        code_chunking_strategy (CodeChunkingStrategy): Optional strategy for chunking code items.
            If provided, code items will be processed using this strategy instead of being
            treated as regular text. Defaults to None (no special code processing).
        always_emit_headings (bool): Whether to emit headings even for empty sections. Defaults to False.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    serializer_provider: BaseSerializerProvider = ChunkingSerializerProvider()
    code_chunking_strategy: BaseCodeChunkingStrategy | None = Field(default=None)
    always_emit_headings: bool = False

    # deprecated:
    merge_list_items: Annotated[bool, Field(deprecated=True)] = True

    def chunk(
        self,
        dl_doc: DLDocument,
        **kwargs: Any,
    ) -> Iterator[BaseChunk]:
        r"""Chunk the provided document.

        Args:
            dl_doc (DLDocument): document to chunk

        Yields:
            Iterator[Chunk]: iterator over extracted chunks
        """
        my_doc_ser = self.serializer_provider.get_serializer(doc=dl_doc)
        heading_by_level: dict[LevelNumber, TitleItem | SectionHeaderItem] = {}
        heading_text_by_level: dict[LevelNumber, str] = {}
        heading_emitted: set[str] = set()
        visited: set[str] = set()
        ser_res = create_ser_result()
        excluded_refs = my_doc_ser.get_excluded_refs(**kwargs)
        traverse_pictures = my_doc_ser.params.traverse_pictures if isinstance(my_doc_ser, DocSerializer) else False
        included_content_layers = my_doc_ser.params.layers if isinstance(my_doc_ser, DocSerializer) else None

        for item, level in dl_doc.iterate_items(
            with_groups=True,
            traverse_pictures=traverse_pictures,
            included_content_layers=included_content_layers,
        ):
            if item.self_ref in excluded_refs:
                continue
            if isinstance(my_doc_ser, DocSerializer) and my_doc_ser._skip_in_walk(node=item, root=None):
                continue
            if isinstance(item, TitleItem | SectionHeaderItem):
                level = item.level if isinstance(item, SectionHeaderItem) else 0

                # prepare to remove shadowed headings as they just went out of scope
                sorted_keys = sorted(heading_by_level)
                keys_to_del = [k for k in sorted_keys if k >= level]

                # before removing, check if headings need to be emitted
                if (
                    keys_to_del
                    and self.always_emit_headings
                    and (leaf_ref := heading_by_level[sorted_keys[-1]].self_ref) not in heading_emitted
                ):
                    yield DocChunk(
                        text="",
                        meta=DocMeta(
                            doc_items=[heading_by_level[k] for k in sorted_keys],
                            headings=[heading_text_by_level[k] for k in sorted_keys],
                            origin=dl_doc.origin,
                        ),
                    )
                    heading_emitted.add(leaf_ref)

                # actually remove shadowed headings
                for k in keys_to_del:
                    heading_by_level.pop(k, None)
                    heading_text_by_level.pop(k, None)

                # capture current heading
                heading_by_level[level] = item
                heading_text = item.text
                if not heading_text and (content := _get_heading_content(item, dl_doc)) is not None:
                    # Rich headings keep their text in inline children. Consume
                    # those children here so they do not become body chunks.
                    heading_text = my_doc_ser.serialize(item=content, visited=visited, is_inline_scope=True).text
                heading_text_by_level[level] = heading_text

                continue
            elif isinstance(item, ListGroup | InlineGroup | DocItem) and item.self_ref not in visited:
                if self.code_chunking_strategy is not None and isinstance(item, CodeItem):
                    yield from self.code_chunking_strategy.chunk_code_item(
                        item=item,
                        doc=dl_doc,
                        doc_serializer=my_doc_ser,
                        visited=visited,
                        **kwargs,
                    )
                    continue

                ser_res = my_doc_ser.serialize(item=item, visited=visited)
            else:
                continue

            if not ser_res.text:
                continue
            if doc_items := [u.item for u in ser_res.spans]:
                sorted_keys = sorted(heading_by_level)
                headings = [heading_text_by_level[k] for k in sorted_keys] or None
                c = DocChunk(
                    text=ser_res.text,
                    meta=DocMeta(
                        doc_items=doc_items,
                        headings=headings,
                        origin=dl_doc.origin,
                    ),
                )
                if self.always_emit_headings and headings:
                    leaf_ref = heading_by_level[sorted_keys[-1]].self_ref
                    heading_emitted.add(leaf_ref)
                yield c

        # if applicable, emit any remaining headings
        if (
            self.always_emit_headings
            and (sorted_keys := sorted(heading_by_level))
            and ((leaf_ref := heading_by_level[sorted_keys[-1]].self_ref) not in heading_emitted)
        ):
            yield DocChunk(
                text="",
                meta=DocMeta(
                    doc_items=[heading_by_level[k] for k in sorted_keys],
                    headings=[heading_text_by_level[k] for k in sorted_keys],
                    origin=dl_doc.origin,
                ),
            )
            heading_emitted.add(leaf_ref)
