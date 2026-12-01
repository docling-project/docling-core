"""Chunker implementation leveraging the document structure."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from typing import Annotated, Any, Optional, Union

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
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
    SectionHeaderItem,
    TableItem,
    TitleItem,
)

_logger = logging.getLogger(__name__)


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


class TripletTableSerializer(BaseTableSerializer, BaseModel):
    """Triplet-based table item serializer."""

    skip_empty_cells: bool = True
    row_separator: str = "\n"

    @staticmethod
    def _clean_cell(value: object) -> str:
        if isinstance(value, str):
            return value.strip()
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return ""
        return str(value).strip()

    @staticmethod
    def _format_cell(row_label: str, col_label: str, val: str) -> str:
        if row_label and col_label:
            return f"{row_label}, {col_label} = {val}"
        if row_label:
            return f"{row_label} = {val}"
        if col_label:
            return f"{col_label} = {val}"
        return val

    @staticmethod
    def _flatten_table_text(table_df: pd.DataFrame) -> str:
        """Last-resort fallback that turns a table into plain text.

        The preferred output of this serializer is the triplet form
        'row, column = value'. When that comes out empty - for example on
        single-cell RichTableCell layout tables where the header and row
        labels are blank - we fall back to this helper so the table still
        contributes something chunkable and does not end up consuming its
        sibling refs.

        Cells are read row by row, blanks are skipped, and the remaining
        values are joined with '. '. So a table like [['A', ''], ['B', 'C']]
        becomes 'A. B. C'.
        """
        return ". ".join(
            text for row in table_df.itertuples(index=False, name=None) for value in row if (text := str(value).strip())
        )

    def _serialize_dataframe(self, table_df: pd.DataFrame) -> str:
        if len(table_df.columns) == 0:
            return ""
        has_named_cols = not isinstance(table_df.columns, pd.RangeIndex)
        cols = [self._clean_cell(col) for col in table_df.columns] if has_named_cols else [""] * len(table_df.columns)

        # Header-only tables produce a dataframe with 0 rows. Emit the
        # header text directly instead of dropping the table on the floor.
        if table_df.shape[0] == 0:
            return ". ".join(c for c in cols if c)

        if table_df.shape[1] == 1:
            if has_named_cols and cols[0]:
                col_name = cols[0]
                raw_values = table_df.iloc[:, 0].to_list()
            else:
                col_name = self._clean_cell(table_df.iloc[0, 0])
                raw_values = table_df.iloc[1:, 0].to_list()
            values = [v for raw in raw_values if (v := self._clean_cell(raw)) or not self.skip_empty_cells]
            if any(values):
                return self.row_separator.join(f"{col_name} = {v}" if col_name else v for v in values)
            return col_name

        row_lines: list[str] = []
        for raw_row in table_df.itertuples(index=False, name=None):
            row_label = self._clean_cell(raw_row[0])
            parts = [
                text
                for j in range(1, len(raw_row))
                if (val := self._clean_cell(raw_row[j])) or not self.skip_empty_cells
                if (text := self._format_cell(row_label, cols[j], val))
            ]
            if parts:
                row_lines.append(". ".join(parts))
            elif row_label:
                row_lines.append(row_label)

        if row_lines:
            return self.row_separator.join(row_lines)
        return self._flatten_table_text(table_df) or ". ".join(c for c in cols if c)

    @override
    def get_header_and_body_lines(
        self,
        *,
        table_text: str,
        **kwargs: Any,
    ) -> tuple[list[str], list[str]]:
        """Split serialized triplet table text into empty headers and newline-preserving body lines."""
        return [], [line for line in table_text.splitlines(True) if line.strip()]

    @override
    def serialize(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs,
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
            table_df = item._export_to_dataframe_with_options(
                doc,
                doc_serializer=doc_serializer,
                **local_kwargs,
            )
            table_text = self._serialize_dataframe(table_df)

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
