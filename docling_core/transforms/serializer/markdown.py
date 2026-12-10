"""Define classes for Markdown serialization."""

import html
import logging
import re
import textwrap
import unicodedata
from enum import Enum
from pathlib import Path, PurePath
from typing import Annotated, Any, ClassVar, Final, NamedTuple, Optional, Union
from urllib.parse import quote, urlsplit, urlunsplit

from pydantic import AnyUrl, BaseModel, Field, PositiveInt
from tabulate import _column_type, tabulate
from typing_extensions import override

from docling_core.transforms.serializer.base import (
    BaseAnnotationSerializer,
    BaseDocSerializer,
    BaseFallbackSerializer,
    BaseFormSerializer,
    BaseInlineSerializer,
    BaseKeyValueSerializer,
    BaseListSerializer,
    BaseMetaSerializer,
    BasePictureSerializer,
    BaseTableSerializer,
    BaseTextSerializer,
    SerializationResult,
)
from docling_core.transforms.serializer.common import (
    CommonParams,
    DocSerializer,
    _escape_uri_path,
    _get_annotation_text,
    _PageBreakSerResult,
    _should_use_legacy_annotations,
    create_ser_result,
    get_inline_content_group,
    hyperlink_uri,
    is_safe_hyperlink,
    markdown_link_destination,
)
from docling_core.types.doc import (
    BaseMeta,
    CaptionPlacement,
    CodeItem,
    CodeLanguageLabel,
    ContentLayer,
    CoordOrigin,
    DescriptionAnnotation,
    DescriptionMetaField,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    FieldItem,
    FieldRegionItem,
    FloatingItem,
    Formatting,
    FormattingFallbackMode,
    FormItem,
    FormulaItem,
    GroupItem,
    ImageRef,
    ImageRefMode,
    InlineGroup,
    KeyValueItem,
    KeywordsMetaField,
    ListGroup,
    ListItem,
    MoleculeMetaField,
    NodeItem,
    PictureClassificationData,
    PictureClassificationMetaField,
    PictureItem,
    PictureMoleculeData,
    PictureTabularChartData,
    ProvenanceItem,
    RichTableCell,
    Script,
    SectionHeaderItem,
    SummaryMetaField,
    TableItem,
    TabularChartMetaField,
    TextItem,
    TitleItem,
    TopicsMetaField,
    TrackItem,
)

_logger = logging.getLogger(__name__)

MARKDOWN_SEPARATOR_ROW_RE: re.Pattern[str] = re.compile(r"^\|(\s*:?-+:?\s*\|)+\s*$")
"""Matches a Markdown table separator row, e.g. ``| - | :---: | --: |``."""


def _cell_content_has_table(item: NodeItem, doc: DoclingDocument) -> bool:
    """Return True if *item* is, or has a descendant that is, a TableItem."""
    if isinstance(item, TableItem):
        return True
    elif isinstance(item, NodeItem):
        for child_ref in item.children:
            if _cell_content_has_table(child_ref.resolve(doc=doc), doc):
                return True
    return False


def _captions_below_item(item: FloatingItem, doc: DoclingDocument) -> bool | None:
    """Tell whether the item's captions sit below the item, judging by bbox centers.

    Returns ``True`` if every caption is centered lower than the item on the page,
    ``False`` if the item has captions located at or above it, and ``None`` if the
    position cannot be determined (no captions, missing provenance, different pages
    or unresolvable page height), in which case the caller keeps its default order.
    """

    def center_y(prov: ProvenanceItem) -> float | None:
        bbox = prov.bbox
        if bbox.coord_origin != CoordOrigin.TOPLEFT:
            page = doc.pages.get(prov.page_no)
            if page is None:
                return None
            bbox = bbox.to_top_left_origin(page_height=page.size.height)
        return (bbox.t + bbox.b) / 2

    if not item.prov or not item.captions:
        return None
    item_prov = item.prov[0]
    item_y = center_y(item_prov)
    if item_y is None:
        return None

    below: list[bool] = []
    for cap_ref in item.captions:
        cap = cap_ref.resolve(doc)
        if not isinstance(cap, DocItem):
            continue
        cap_prov = next((p for p in cap.prov if p.page_no == item_prov.page_no), None)
        if cap_prov is None or (cap_y := center_y(cap_prov)) is None:
            return None
        below.append(cap_y > item_y)
    return all(below) if below else None


def _caption_goes_after(
    item: FloatingItem,
    doc: DoclingDocument,
    params: "MarkdownParams",
    standard_after: bool,
) -> bool:
    """Decide whether the item's captions are serialized after the item.

    ``standard_after`` is the item type's default order, used for ``STANDARD``
    placement and whenever ``LAYOUT`` placement cannot determine the position.
    """
    if params.caption_placement == CaptionPlacement.LAYOUT:
        below = _captions_below_item(item, doc)
        if below is not None:
            return below
    return standard_after


def _mark_subtree_visited(
    item: NodeItem,
    doc: DoclingDocument,
    visited: set[str],
) -> None:
    """Recursively add *item* and all its descendants to *visited*.

    When a nested table inside a RichTableCell is flattened, its items are
    never passed through the normal serialize() path that would mark them
    visited.  Calling this keeps the visited set consistent so the document
    serializer does not emit those items again at the top level.
    """
    if isinstance(item, NodeItem):
        visited.add(item.self_ref)
        for child_ref in item.children:
            _mark_subtree_visited(child_ref.resolve(doc=doc), doc, visited)


def _collect_subtree_text(item: NodeItem, doc: DoclingDocument, excluded_refs: set[str]) -> str:
    """Collect all text from *item*'s subtree, flattening nested tables.

    Returns every piece of text found, joined with spaces (the runs of an inline
    group are concatenated as they are), so that the content of a nested table is
    preserved in a flat, readable form.

    For TableItems the text is pulled from ``data.grid`` cells directly;
    RichTableCells are resolved through their references, without visiting the
    table children again. Exclusions apply during flattening just as they do
    during normal serialization.
    """
    parts: list[str] = []

    if isinstance(item, TableItem):
        if item.self_ref in excluded_refs:
            return ""
        # `grid` repeats a spanning cell in every slot it covers; flatten each rich cell only once,
        # since its subtree would otherwise be walked once per slot (exponential for nested tables).
        seen_rich_origins: set[tuple[int, int]] = set()
        for row in item.data.grid:
            for cell in row:
                if isinstance(cell, RichTableCell):
                    origin = (cell.start_row_offset_idx, cell.start_col_offset_idx)
                    if origin in seen_rich_origins:
                        continue
                    seen_rich_origins.add(origin)
                    cell_text = _collect_subtree_text(cell.ref.resolve(doc), doc, excluded_refs)
                else:
                    cell_text = cell.text
                if cell_text:
                    parts.append(cell_text)
        return " ".join(parts)

    if isinstance(item, TextItem) and item.self_ref not in excluded_refs and item.text:
        parts.append(item.text)

    if isinstance(item, NodeItem):
        for child_ref in item.children:
            child = child_ref.resolve(doc=doc)
            child_text = _collect_subtree_text(child, doc, excluded_refs)
            if child_text:
                parts.append(child_text)

    # Inline runs carry their own boundary whitespace; everything else is joined as blocks.
    return ("" if isinstance(item, InlineGroup) else " ").join(parts)


def _longest_backtick_run(text: str) -> int:
    """Return the length of the longest consecutive backtick sequence in text."""
    return max((len(m) for m in re.findall(r"`+", text)), default=0)


def _code_span(text: str) -> str:
    """Wrap text in a code span whose delimiter no backtick run inside can close."""
    ticks = "`" * (_longest_backtick_run(text) + 1)
    # CommonMark normalizes line endings, then removes one paired edge space unless all spaces.
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ")
    needs_space_padding = normalized.startswith(" ") and normalized.endswith(" ") and bool(normalized.strip(" "))
    pad = " " if text.startswith("`") or text.endswith("`") or needs_space_padding else ""
    return f"{ticks}{pad}{text}{pad}{ticks}"


def _code_block(text: str, *, lang: str = "") -> str:
    """Wrap text in a fenced code block whose fence is longer than any backtick run inside."""
    fence = "`" * max(3, _longest_backtick_run(text) + 1)
    return f"{fence}{lang}\n{text}\n{fence}"


class OrigListItemMarkerMode(str, Enum):
    """Display mode for original list item marker."""

    NEVER = "never"
    ALWAYS = "always"
    AUTO = "auto"


class MarkdownParams(CommonParams):
    """Markdown-specific serialization parameters."""

    layers: set[ContentLayer] = {ContentLayer.BODY}
    image_mode: ImageRefMode = ImageRefMode.PLACEHOLDER
    image_placeholder: str = "<!-- image -->"
    enable_chart_tables: bool = True
    indent: int = 4
    wrap_width: PositiveInt | None = None
    page_break_placeholder: str | None = None  # e.g. "<!-- page break -->"
    escape_underscores: bool = True
    escape_html: bool = True
    mark_meta: bool = Field(default=False, description="Mark meta sections.")
    include_annotations: bool = Field(
        default=True,
        description="Include legacy annotations. Has no effect on meta-based output.",
        deprecated="Setting this to False only suppresses legacy `annotations`; use `blocked_meta_names` to suppress specific meta fields.",
    )
    mark_annotations: bool = Field(
        default=False,
        description="Mark annotation sections.",
        deprecated="Use mark_meta instead.",
    )
    orig_list_item_marker_mode: OrigListItemMarkerMode = OrigListItemMarkerMode.AUTO
    ensure_valid_list_item_marker: bool = True
    formatting_fallback_mode: FormattingFallbackMode = Field(
        default=FormattingFallbackMode.NONE,
        description=(
            "How to render formatting that has no Markdown syntax (underline, subscript, "
            "superscript): drop it (`none`) or use HTML tags (`html`)."
        ),
    )
    format_code_blocks: bool = Field(
        default=True,
        description="Whether to wrap code items in markdown code formatting (e.g. backticks).",
    )
    compact_tables: Annotated[
        bool,
        Field(
            description=(
                "Whether to use compact table format without column padding. "
                "When False (default), tables use padded columns for better visual formatting. "
                "When True, tables use minimal whitespace, which is better for large tables and downstream processing."
            )
        ),
    ] = False
    include_picture_classification: bool = Field(
        default=True,
        description="Include the picture classification prediction (the image's predicted class).",
    )
    caption_placement: CaptionPlacement = Field(
        default=CaptionPlacement.STANDARD,
        description=(
            "Where captions go relative to their item. 'standard' keeps the per-type order "
            "(before tables and pictures, after code and formulas); 'layout' places a caption "
            "after its item if the caption's bbox center is lower on the page, else before, "
            "falling back to 'standard' when positions are unavailable."
        ),
    )


class MarkdownTextSerializer(BaseModel, BaseTextSerializer):
    """Markdown-specific text item serializer."""

    def _md_line_breaks(self, text: str) -> str:
        """Replace single newlines with GFM hard line breaks (two trailing spaces).

        A single `\\n` becomes `"  \\n"` (two trailing spaces) so Markdown
        renderers honour the line break.  Double newlines (`\\n\\n`) are left
        intact because they represent a paragraph break, which is already handled
        by the document serializer joining parts with `"\\n\\n"`.
        Override to disable or change this behaviour in subclasses.
        """
        paragraphs = text.split("\n\n")
        processed = [para.replace("\n", "  \n") for para in paragraphs]
        return "\n\n".join(processed)

    def _heading_line_breaks(self, text: str) -> str:
        """Replace newlines in heading text with a space.

        GFM headings cannot span multiple lines, so `\\n` is collapsed to a
        space rather than a hard line break.  Override to change this behaviour
        in subclasses.
        """
        return text.replace("\n", " ")

    @override
    def serialize(
        self,
        *,
        item: TextItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        is_inline_scope: bool = False,
        in_table_cell: bool = False,
        visited: set[str] | None = None,  # refs of visited items
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the passed text item to Markdown.

        Args:
            item: The text item to serialize.
            doc_serializer: The parent document serializer.
            doc: The document the item belongs to.
            is_inline_scope: Whether serialization happens in an inline context
                (e.g. inside an InlineGroup). Affects delimiter and code/formula
                wrapping.
            in_table_cell: Whether the item is being rendered inside a table
                cell. When ``True``, heading markers are suppressed because the
                Markdown spec does not allow headings inside tables.
            visited: Set of already-visited item refs used to prevent duplicate
                serialization.
            **kwargs: Additional keyword arguments forwarded to
                ``MarkdownParams``.

        Returns:
            The serialization result containing the rendered Markdown text.
        """
        my_visited = visited if visited is not None else set()
        params = MarkdownParams(**kwargs)
        res_parts: list[SerializationResult] = []
        escape_html = kwargs.get("escape_html")
        escape_underscores = kwargs.get("escape_underscores")
        content_indent = ""

        child_group = self._inline_content_group(item, doc)
        if child_group is not None:
            text = doc_serializer.serialize(item=child_group, visited=my_visited, **kwargs).text
            if isinstance(item, TitleItem | SectionHeaderItem):
                # Inline runs already carry GFM hard breaks, which a heading line cannot hold.
                text = self._heading_line_breaks(text.replace("  \n", "\n"))
            processing_pending = False
        else:
            text = item.text
            processing_pending = True

        if item.label in (DocItemLabel.CHECKBOX_SELECTED, DocItemLabel.CHECKBOX_UNSELECTED):
            box = "[x]" if item.label == DocItemLabel.CHECKBOX_SELECTED else "[ ]"
            # The syntax needs a space after the box, unless the text brings its own.
            text = f"- {box}{text}" if text[:1].isspace() else f"- {box} {text}"
        if isinstance(item, ListItem | TitleItem | SectionHeaderItem):
            if child_group is None:
                # case where processing/formatting should be applied first (in inner scope)
                if isinstance(item, TitleItem | SectionHeaderItem):
                    # Headings cannot span multiple lines; replace newlines with a
                    # space so "Hello\nWorld" becomes "# Hello World", not "# Hello\nWorld".
                    text = self._heading_line_breaks(text)
                elif isinstance(item, ListItem):
                    # Apply GFM hard line breaks inside list item text before
                    # post_process wraps it in formatting/hyperlink markers.
                    text = self._md_line_breaks(text)
                text = doc_serializer.post_process(
                    text=text,
                    escape_html=escape_html,
                    escape_underscores=escape_underscores,
                    formatting=item.formatting,
                    hyperlink=item.hyperlink,
                    **{k: v for k, v in kwargs.items() if k not in ("escape_html", "escape_underscores")},
                )
                processing_pending = False

            if isinstance(item, ListItem):
                pieces: list[str] = []
                # Any Unicode letter or digit (as in a), ① or 第一条) makes the
                # original marker informative; bullet glyphs (•, ◦) do not.
                case_auto = params.orig_list_item_marker_mode == OrigListItemMarkerMode.AUTO and any(
                    char.isalnum() for char in item.marker
                )
                case_already_valid = (
                    params.ensure_valid_list_item_marker
                    and params.orig_list_item_marker_mode != OrigListItemMarkerMode.NEVER
                    and (item.marker in ["-", "*", "+"] or re.fullmatch(r"\d+\.", item.marker))
                )

                # wrap with outer marker (if applicable)
                if params.ensure_valid_list_item_marker and not case_already_valid:
                    md_marker = "-"
                    if item.parent is None:
                        _logger.warning(f"ListItem {item} must have a parent")
                    else:
                        list_group = item.parent.resolve(doc)
                        if not isinstance(list_group, ListGroup):
                            _logger.warning(f"Expected ListGroup, got {type(list_group)}")
                        elif list_group.first_item_is_enumerated(doc) and (
                            params.orig_list_item_marker_mode != OrigListItemMarkerMode.AUTO or not item.marker
                        ):
                            pos = -1
                            for i, child in enumerate(list_group.children):
                                if child.resolve(doc) == item:
                                    pos = i
                                    break
                            md_marker = f"{pos + 1}."
                    pieces.append(md_marker)

                # include original marker (if applicable)
                if item.marker and (
                    params.orig_list_item_marker_mode == OrigListItemMarkerMode.ALWAYS
                    or case_auto
                    or case_already_valid
                ):
                    pieces.append(item.marker)

                pieces.append(text)
                text_part = " ".join(pieces)
                content_indent = " " * (len(pieces[0]) + 1) if len(pieces) > 1 else ""
            else:
                text_part = self._format_heading(text, item, in_table_cell=in_table_cell)
        elif isinstance(item, CodeItem):
            if params.format_code_blocks:
                # inline items and all hyperlinks: format as code span
                bt = is_inline_scope or (params.include_hyperlinks and item.hyperlink)
                lang = item.code_language.value.lower() if item.code_language != CodeLanguageLabel.UNKNOWN else ""
                text_part = _code_span(text) if bt else _code_block(text, lang=lang)
            else:
                text_part = text
            escape_html = False
            escape_underscores = False
        elif isinstance(item, FormulaItem):
            if text:
                text_part = f"${text}$" if is_inline_scope else f"$${text}$$"
            elif item.orig:
                text_part = "<!-- formula-not-decoded -->"
            else:
                text_part = ""
            escape_html = False
            escape_underscores = False
        elif params.wrap_width:
            # although wrapping is not guaranteed if post-processing makes changes
            text_part = textwrap.fill(text, width=params.wrap_width)
        else:
            # Apply GFM hard line breaks: single \n -> "  \n", \n\n preserved.
            text_part = self._md_line_breaks(text)

        if text_part:
            text_res = create_ser_result(text=text_part, span_source=item)
            res_parts.append(text_res)

        if isinstance(item, ListItem):
            res_parts.extend(
                self._serialize_list_continuations(
                    item=item,
                    doc_serializer=doc_serializer,
                    doc=doc,
                    visited=my_visited,
                    content_indent=content_indent,
                    **kwargs,
                )
            )

        if isinstance(item, FloatingItem):
            ftn_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
            if ftn_res.text:
                res_parts.append(ftn_res)
            cap_res = doc_serializer.serialize_captions(item=item, **kwargs)
            if cap_res.text:
                if _caption_goes_after(item, doc, params, standard_after=True):
                    res_parts.append(cap_res)
                else:
                    res_parts.insert(0, cap_res)

        texts = [r.text for r in res_parts]
        sep = " " if is_inline_scope else "\n\n"
        if isinstance(item, ListItem) and len(texts) > 1:
            # A blank line after a marker without text ends the item: the first block goes on the next line.
            first_sep = "\n" if text_part and child_group is None and item.text == "" else sep
            # MarkdownListSerializer joins the items with "\n": the trailing "\n" makes a blank line before the next one.
            text = f"{texts[0]}{first_sep}{sep.join(texts[1:])}\n"
        else:
            text = sep.join(texts)
        if processing_pending:
            text = doc_serializer.post_process(
                text=text,
                escape_html=escape_html,
                escape_underscores=escape_underscores,
                formatting=item.formatting,
                hyperlink=item.hyperlink,
                **{k: v for k, v in kwargs.items() if k not in ("escape_html", "escape_underscores")},
            )
        return create_ser_result(text=text, span_source=res_parts)

    @staticmethod
    def _inline_content_group(item: TextItem, doc: DoclingDocument) -> InlineGroup | None:
        """Return the inline group that holds the text of an item with empty text.

        For a list item the group only has to be the first child, because continuation
        blocks can follow it.

        Args:
            item: The text item to inspect.
            doc: The document used to resolve the children of the item.

        Returns:
            The inline group that is the text of the item, or `None`.
        """
        if isinstance(item, ListItem) and item.text == "" and item.children:
            first_child = item.children[0].resolve(doc)
            return first_child if isinstance(first_child, InlineGroup) else None
        return get_inline_content_group(item, doc)

    def _serialize_list_continuations(
        self,
        *,
        item: ListItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        visited: set[str],
        content_indent: str,
        **kwargs: Any,
    ) -> list[SerializationResult]:
        """Serialize the block children of a list item, indented to its content column."""
        # an item whose children are only sub-lists is left to the list serializer
        if all(c.cref in visited or isinstance(c.resolve(doc), ListGroup) for c in item.children):
            return []
        parts = doc_serializer.get_parts(item=item, visited=visited, **kwargs)
        for part in parts:
            part.text = textwrap.indent(part.text, content_indent)
        return parts

    def _format_heading(
        self,
        text: str,
        item: TitleItem | SectionHeaderItem,
        in_table_cell: bool = False,
    ) -> str:
        """Format a heading or title item as a Markdown heading string.

        The number of ``#`` markers is capped at 6, the deepest level Markdown
        supports. Override this method to customize heading representation in
        subclasses.

        Args:
            text: The heading text content, already post-processed.
            item: The title or section header item being formatted.
            in_table_cell: When ``True``, returns plain text without ``#``
                markers because headings are not valid inside Markdown tables
                per the Markdown spec.

        Returns:
            The formatted heading string, e.g. ``"## My heading"`` for a
            level-1 section header, or plain ``text`` when inside a table cell.
        """
        if in_table_cell:
            return text
        num_hashes = 1 if isinstance(item, TitleItem) else min(item.level + 1, 6)
        return f"{num_hashes * '#'} {text}"


class MarkdownMetaSerializer(BaseModel, BaseMetaSerializer):
    """Markdown-specific meta serializer."""

    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's meta."""
        params = MarkdownParams(**kwargs)
        return create_ser_result(
            text="\n\n".join(
                [
                    tmp
                    for key in (list(item.meta.__class__.model_fields) + list(item.meta.get_custom_part()))
                    if (
                        (params.allowed_meta_names is None or key in params.allowed_meta_names)
                        and (key not in params.blocked_meta_names)
                        and (
                            tmp := self._serialize_meta_field(
                                item.meta,
                                key,
                                params.mark_meta,
                                include_picture_classification=params.include_picture_classification,
                            )
                        )
                    )
                ]
                if item.meta
                else []
            ),
            span_source=item if isinstance(item, DocItem) else [],
            # NOTE for now using an empty span source for GroupItems
        )

    def _serialize_meta_field(
        self,
        meta: BaseMeta,
        name: str,
        mark_meta: bool,
        *,
        include_picture_classification: bool = True,
        **kwargs: Any,
    ) -> str | None:
        if (field_val := getattr(meta, name)) is not None:
            if isinstance(field_val, SummaryMetaField):
                txt = field_val.text
            elif isinstance(field_val, KeywordsMetaField | TopicsMetaField):
                txt = ", ".join(field_val.values)
            elif isinstance(field_val, DescriptionMetaField):
                txt = field_val.text
            elif isinstance(field_val, PictureClassificationMetaField):
                if not include_picture_classification:
                    return None
                txt = self._humanize_text(field_val.get_main_prediction().class_name)
            elif isinstance(field_val, MoleculeMetaField):
                txt = field_val.smi
            elif isinstance(field_val, TabularChartMetaField):
                temp_doc = DoclingDocument(name="temp")
                temp_table = temp_doc.add_table(data=field_val.chart_data)
                table_content = temp_table.export_to_markdown(temp_doc).strip()
                if table_content:
                    txt = table_content
                else:
                    return None
            elif tmp := str(field_val or ""):
                txt = tmp
            else:
                return None
            return f"[{self._humanize_text(name, title=True)}] {txt}" if mark_meta else txt
        else:
            return None


class MarkdownAnnotationSerializer(BaseModel, BaseAnnotationSerializer):
    """Markdown-specific annotation serializer."""

    @override
    def serialize(
        self,
        *,
        item: DocItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's annotations."""
        params = MarkdownParams(**kwargs)

        res_parts: list[SerializationResult] = []
        for ann in item.get_annotations():
            if isinstance(ann, PictureClassificationData) and not params.include_picture_classification:
                continue
            if isinstance(
                ann,
                PictureClassificationData | DescriptionAnnotation | PictureMoleculeData,
            ):
                if ann_text := _get_annotation_text(ann):
                    ann_res = create_ser_result(
                        text=(
                            (f'<!--<annotation kind="{ann.kind}">-->{ann_text}<!--<annotation/>-->')
                            if params.mark_annotations
                            else ann_text
                        ),
                        span_source=item,
                    )
                    res_parts.append(ann_res)
        return create_ser_result(
            text="\n\n".join([r.text for r in res_parts if r.text]),
            span_source=item,
        )


def _count_header_rows(item: TableItem) -> int:
    """Count the leading grid rows that form the Markdown column header.

    The header block is determined by ``TableData._count_column_header_rows``.

    Args:
        item: The table whose header rows are to be counted.

    Returns:
        The number of leading rows that form the column header, with two
        special cases:

        - 1 when the table carries no ``column_header`` flags at all, so
          that tables from backends (or doctags round-trips) that never set the
          flag keep rendering their first row as the header.
        - 0 when ``column_header`` flags exist but none starts on row 0
          (i.e. the flags begin on a later row).  The caller treats this as
          "no promotable header block", and every row stays in the body.
    """
    grid = item.data.grid
    num_headers = item.data._count_column_header_rows(grid=grid)
    if num_headers == 0 and grid and not any(cell.column_header for row in grid[1:] for cell in row):
        return 1
    return num_headers


HEADER_ROW_SEPARATOR = " - "
"""Joins the cells of a stacked column header into a single Markdown header row."""


def _flatten_header_rows(header_rows: list[list[str]], num_cols: int) -> list[str]:
    """Collapse stacked header rows into the single header row GFM allows.

    Per-column, the texts from each header row are joined with
    ``HEADER_ROW_SEPARATOR`` after dropping consecutive duplicates.  The
    duplicate-dropping handles row-spanning cells: ``TableData.grid`` repeats a
    spanning cell's text into every row it covers, so the repeated occurrences
    are suppressed rather than joined to themselves.

    Args:
        header_rows: The rendered cell texts for each header row, in row order.
            Each inner list has one entry per column.
        num_cols: The number of columns in the table, used to size the result
            and to guard against ragged rows.

    Returns:
        A list of ``num_cols`` strings, one per column, each being the
        ``HEADER_ROW_SEPARATOR``-joined non-duplicate texts from that column's
        header rows.  An empty list of ``header_rows`` returns
        ``[""] * num_cols``.

    Note:
        The deduplication is position-based, not span-aware: any two adjacent
        header rows that happen to carry the same text in the same column will
        have the second occurrence silently dropped, regardless of whether it
        comes from a spanning cell or from two independent header levels that
        share a label.  GFM has no way to represent more than one header row,
        so this is an unavoidable lossy flattening.
    """
    if not header_rows:
        return [""] * num_cols
    flattened = []
    for col_idx in range(num_cols):
        parts: list[str] = []
        for row in header_rows:
            text = row[col_idx] if col_idx < len(row) else ""
            if text and (not parts or parts[-1] != text):
                parts.append(text)
        flattened.append(HEADER_ROW_SEPARATOR.join(parts))
    return flattened


class MarkdownTableSerializer(BaseTableSerializer):
    """Markdown-specific table item serializer.

    Markdown pipe tables have exactly one header row and no spans, so a table's
    column headers are resolved to a single row as follows:

    - a table with no cell marked ``column_header`` keeps row 0 as the header
    - otherwise the leading run of rows holding ``column_header`` cells is the
      header, and per column those cells are joined in the order they appear
      with ``HEADER_ROW_SEPARATOR``, so ``native backend`` above ``TTS``
      becomes ``native backend - TTS``
    """

    @override
    def get_header_and_body_lines(
        self,
        *,
        table_text: str,
        **kwargs: Any,
    ) -> tuple[list[str], list[str]]:
        """Split a serialized Markdown table into header and body lines.

        Locates the separator row (``| - | - |``) to identify the boundary
        between preamble, header, and body.  Any content before the header row
        — including captions that themselves start with ``|`` — is treated as
        preamble and excluded from the returned header lines.
        Returns ``([], all_lines)`` when no separator row can be found or the
        separator is on the first line (no header row above it).

        Args:
            table_text: A serialized Markdown table, possibly preceded by a
                caption or blank lines.

        Returns:
            A tuple ``(header_lines, body_lines)`` where ``header_lines`` holds
            the header row and its separator row, and ``body_lines`` holds the
            remaining data rows.
        """
        all_lines = table_text.splitlines(True)
        sep_idx = next((i for i, l in enumerate(all_lines) if MARKDOWN_SEPARATOR_ROW_RE.match(l.rstrip("\n"))), None)
        if sep_idx is None or sep_idx == 0:
            return [], all_lines
        header_lines = all_lines[sep_idx - 1 : sep_idx + 1]
        body_lines = all_lines[sep_idx + 1 :]
        return header_lines, body_lines

    @staticmethod
    def _compact_table(table_text: str) -> str:
        """Remove padding from a markdown table.

        Args:
            table_text: Padded markdown table string

        Returns:
            Compact markdown table string
        """
        lines = table_text.split("\n")
        compact_lines = []

        for i, line in enumerate(lines):
            if not line:
                continue

            parts = line.split("|")[1:-1]

            # For separator line (second line), preserve alignment marks
            if i == 1:
                compact_parts = []
                for part in parts:
                    p = part.strip()
                    if p.startswith(":") and p.endswith(":"):
                        compact_parts.append(":-:")
                    elif p.startswith(":"):
                        compact_parts.append(":-")
                    elif p.endswith(":"):
                        compact_parts.append("-:")
                    else:
                        compact_parts.append("-")
            else:
                compact_parts = [part.strip() for part in parts]

            compact_lines.append("| " + " | ".join(compact_parts) + " |")

        return "\n".join(compact_lines)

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
        if kwargs.get("_nested_in_table"):
            visited: set[str] = kwargs.get("visited") or set()
            _mark_subtree_visited(item, doc, visited)
            return create_ser_result(
                text=_collect_subtree_text(item, doc, doc_serializer.get_excluded_refs(**kwargs)),
                span_source=item,
            )

        params = MarkdownParams(**kwargs)
        res_parts: list[SerializationResult] = []

        cap_res = doc_serializer.serialize_captions(
            item=item,
            **kwargs,
        )
        cap_after = _caption_goes_after(item, doc, params, standard_after=False)
        if cap_res.text and not cap_after:
            res_parts.append(cap_res)

        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            if _should_use_legacy_annotations(params=params, item=item):
                ann_res = doc_serializer.serialize_annotations(
                    item=item,
                    **kwargs,
                )
                if ann_res.text:
                    res_parts.append(ann_res)

            rows = []
            rich_texts: dict[tuple[int, int], str] = {}
            for row in item.data.grid:
                rendered_row = []
                for col in row:
                    if isinstance(col, RichTableCell):
                        key = (col.start_row_offset_idx, col.start_col_offset_idx)
                        if key not in rich_texts:
                            ref_item = col.ref.resolve(doc=doc)
                            inner_kwargs = {**kwargs, "_nested_in_table": True, "in_table_cell": True}
                            rich_texts[key] = doc_serializer.serialize(
                                item=ref_item,
                                **inner_kwargs,
                            ).text
                        cell_text = rich_texts[key]
                    else:
                        cell_text = col.text or ""
                    # Newlines and pipes must be escaped in every cell so the
                    # markdown table stays valid.
                    rendered_row.append(cell_text.replace("\n", " ").replace("|", "&#124;"))
                rows.append(rendered_row)
            if len(rows) > 0:
                # Resolve the column headers to the single row GFM allows
                num_headers = _count_header_rows(item)
                header_row = _flatten_header_rows(rows[:num_headers], len(rows[0]))
                body_rows = rows[num_headers:]
                # Always disable numparse to prevent silent precision loss in numeric values
                # Use tabulate's _column_type to detect numeric columns for right-alignment
                colalign = []
                if body_rows:
                    num_cols = len(rows[0])
                    for col_idx in range(num_cols):
                        col_values = [row[col_idx] if col_idx < len(row) else "" for row in body_rows]
                        col_type = _column_type(col_values)
                        colalign.append("right" if col_type in (int, float) else "left")
                table_text = tabulate(
                    body_rows,
                    headers=header_row,
                    tablefmt="github",
                    disable_numparse=True,
                    colalign=tuple(colalign) if colalign else None,
                )

                if params.compact_tables:
                    table_text = self._compact_table(table_text)
            else:
                table_text = ""
            if table_text:
                res_parts.append(create_ser_result(text=table_text, span_source=item))

        ftn_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
        if ftn_res.text:
            res_parts.append(ftn_res)

        if cap_res.text and cap_after:
            res_parts.append(cap_res)

        text_res = "\n\n".join([r.text for r in res_parts])

        return create_ser_result(text=text_res, span_source=res_parts)


class MarkdownPictureSerializer(BasePictureSerializer):
    """Markdown-specific picture item serializer."""

    @override
    def serialize(
        self,
        *,
        item: PictureItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        params = MarkdownParams(**kwargs)

        res_parts: list[SerializationResult] = []

        cap_res = doc_serializer.serialize_captions(
            item=item,
            **kwargs,
        )
        cap_after = _caption_goes_after(item, doc, params, standard_after=False)
        if cap_res.text and not cap_after:
            res_parts.append(cap_res)

        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            if _should_use_legacy_annotations(params=params, item=item):
                ann_res = doc_serializer.serialize_annotations(
                    item=item,
                    **kwargs,
                )
                if ann_res.text:
                    res_parts.append(ann_res)

            img_res = self._serialize_image_part(
                item=item,
                doc=doc,
                image_mode=params.image_mode,
                image_placeholder=params.image_placeholder,
            )
            if img_res.text:
                res_parts.append(img_res)

        if params.enable_chart_tables and _should_use_legacy_annotations(
            params=params,
            item=item,
            kind=PictureTabularChartData.model_fields["kind"].default,
        ):
            # Check if picture has attached PictureTabularChartData
            tabular_chart_annotations = [ann for ann in item.annotations if isinstance(ann, PictureTabularChartData)]
            if len(tabular_chart_annotations) > 0:
                temp_doc = DoclingDocument(name="temp")
                temp_table = temp_doc.add_table(data=tabular_chart_annotations[0].chart_data)
                md_table_content = temp_table.export_to_markdown(temp_doc)
                if len(md_table_content) > 0:
                    res_parts.append(create_ser_result(text=md_table_content, span_source=item))

        ftn_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
        if ftn_res.text:
            res_parts.append(ftn_res)

        if cap_res.text and cap_after:
            res_parts.append(cap_res)

        text_res = "\n\n".join([r.text for r in res_parts if r.text])

        return create_ser_result(text=text_res, span_source=res_parts)

    def _serialize_image_part(
        self,
        item: FloatingItem,
        doc: DoclingDocument,
        image_mode: ImageRefMode,
        image_placeholder: str,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the image of a picture, or the cover of a track, by the image mode."""
        error_response = (
            "<!-- 🖼️❌ Image not available. Please use `PdfPipelineOptions(generate_picture_images=True)` -->"
        )
        if image_mode == ImageRefMode.PLACEHOLDER:
            text_res = image_placeholder
        elif image_mode == ImageRefMode.EMBEDDED:
            # short-cut: we already have the image in base64
            if (
                isinstance(item.image, ImageRef)
                and isinstance(item.image.uri, AnyUrl)
                and item.image.uri.scheme == "data"
            ):
                text = f"![Image]({markdown_link_destination(item.image.uri)})"
                text_res = text
            else:
                # get the item.image._pil or crop it out of the page-image
                img = item.get_image(doc=doc)

                if img is not None:
                    imgb64 = item._image_to_base64(img)
                    text = f"![Image](data:image/png;base64,{imgb64})"

                    text_res = text
                else:
                    text_res = error_response
        elif image_mode == ImageRefMode.REFERENCED:
            if not isinstance(item.image, ImageRef) or (
                isinstance(item.image.uri, AnyUrl) and item.image.uri.scheme == "data"
            ):
                text_res = image_placeholder
            else:
                text_res = f"![Image]({self._escape_uri_path(item.image.uri)})"
        else:
            text_res = image_placeholder

        return create_ser_result(text=text_res, span_source=item)

    @staticmethod
    def _escape_uri_path(value: AnyUrl | PurePath) -> str:
        """Encode a URL or filesystem path as a Markdown link destination."""
        return _escape_uri_path(value)


class MarkdownKeyValueSerializer(BaseKeyValueSerializer):
    """Markdown-specific key-value item serializer."""

    @override
    def serialize(
        self,
        *,
        item: KeyValueItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        # TODO add actual implementation
        if item.self_ref not in doc_serializer.get_excluded_refs():
            return create_ser_result(
                text="<!-- missing-key-value-item -->",
                span_source=item,
            )
        else:
            return create_ser_result()


class MarkdownFormSerializer(BaseFormSerializer):
    """Markdown-specific form item serializer."""

    @override
    def serialize(
        self,
        *,
        item: FormItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        # TODO add actual implementation
        if item.self_ref not in doc_serializer.get_excluded_refs():
            return create_ser_result(
                text="<!-- missing-form-item -->",
                span_source=item,
            )
        else:
            return create_ser_result()


class MarkdownListSerializer(BaseModel, BaseListSerializer):
    """Markdown-specific list serializer."""

    @override
    def serialize(
        self,
        *,
        item: ListGroup,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        list_level: int = 0,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,  # refs of visited items
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        params = MarkdownParams(**kwargs)
        my_visited = visited if visited is not None else set()
        parts = doc_serializer.get_parts(
            item=item,
            list_level=list_level + 1,
            is_inline_scope=is_inline_scope,
            visited=my_visited,
            **kwargs,
        )
        sep = "\n"
        my_parts: list[SerializationResult] = []
        for p in parts:
            if (
                my_parts
                and p.text
                and p.spans
                and p.spans[0].item.parent
                and isinstance(p.spans[0].item.parent.resolve(doc), InlineGroup)
            ):
                # append to last; a group that is the child of a text item keeps the host separator
                group = p.spans[0].item.parent.resolve(doc)
                host = group.parent.resolve(doc) if group.parent else None
                sep_host = " " if isinstance(host, TextItem) and host.text else ""
                my_parts[-1].text = f"{my_parts[-1].text}{sep_host}{p.text}"
                my_parts[-1].spans.extend(p.spans)
            else:
                my_parts.append(p)

        indent_str = list_level * params.indent * " "
        my_texts: list[str] = []
        item_seen = False
        for c in my_parts:
            sublist = self._sublist_child_of_part(part=c, item=item, doc=doc)
            if sublist is not None and not item_seen:
                # Markdown has no sub-list without a parent item: an indented block
                # with no item before it is an indented code block, so hang the
                # sub-list on an empty item of this list.
                marker = self._orphan_sublist_marker(sublist=sublist, item=item, doc=doc)
                my_texts.append(
                    self._fold_orphan_sublist(text=c.text, marker=marker, indent_str=indent_str, indent=params.indent)
                )
            elif c.text and c.text[0] == " ":
                # avoid additional marker on already evaled sublists
                my_texts.append(c.text)
            else:
                my_texts.append(textwrap.indent(c.text, indent_str))
            if not isinstance(c, _PageBreakSerResult):
                item_seen = True
        text_res = ""
        for i, text in enumerate(my_texts):
            if i:
                # a page break is a block-level marker, so it gets the document
                # scope separator on both sides instead of the list one
                text_res += (
                    "\n\n"
                    if isinstance(my_parts[i], _PageBreakSerResult) or isinstance(my_parts[i - 1], _PageBreakSerResult)
                    else sep
                )
            text_res += text
        # drop the trailing "\n" that MarkdownTextSerializer adds to the last item
        return create_ser_result(text=text_res.rstrip("\n"), span_source=my_parts)

    @staticmethod
    def _sublist_child_of_part(*, part: SerializationResult, item: ListGroup, doc: DoclingDocument) -> ListGroup | None:
        """Return the child ListGroup of ``item`` that ``part`` was serialized from, if any.

        The spans of a part lead back to the child of the list it belongs to: a list item,
        or a sub-list that is a child of the list group rather than of a list item.
        """
        if not part.spans:
            return None
        node: NodeItem = part.spans[0].item
        while node.parent is not None:
            parent = node.parent.resolve(doc)
            if parent.self_ref == item.self_ref:
                return node if isinstance(node, ListGroup) else None
            node = parent
        return None

    @staticmethod
    def _fold_orphan_sublist(*, text: str, marker: str, indent_str: str, indent: int) -> str:
        """Put ``marker`` in front of the first line of an already indented sub-list.

        The marker goes on the same line as the sub-list's first item: a bare marker on a
        line of its own would be read as a setext heading underline when a paragraph line
        (the text of an enclosing list item) precedes it. The marker is padded so that the
        sub-list's own markers stay at the content column of the new item, which keeps the
        following lines of the sub-list in that same list instead of nested one level deeper.
        """
        first, newline, rest = text.partition("\n")
        gap = " " * min(max(indent - len(marker), 1), 4)
        return f"{indent_str}{marker}{gap}{first.lstrip()}{newline}{rest}"

    @staticmethod
    def _orphan_sublist_marker(*, sublist: ListGroup, item: ListGroup, doc: DoclingDocument) -> str:
        """Return the marker of the empty item that holds a sub-list no item precedes.

        The marker follows the numbering of the list: the position of the sub-list among the
        children of the list when the list is enumerated, a dash otherwise.
        """
        if item.first_item_is_enumerated(doc):
            for pos, child in enumerate(item.children):
                if child.cref == sublist.self_ref:
                    return f"{pos + 1}."
        return "-"


_MD_WHITESPACE_CODES: Final = frozenset({0x09, 0x0A, 0x0B, 0x0C, 0x0D})


def _md_is_whitespace(char: str) -> bool:
    """Whether ``char`` is whitespace for CommonMark delimiter flanking.

    CommonMark counts every Unicode ``Zs`` character (including U+00A0 and the
    ideographic space U+3000) plus tab, LF, VT, FF and CR. The empty string stands
    for the start or end of the inline text, which CommonMark treats as whitespace.
    """
    if char == "":
        return True
    return ord(char) in _MD_WHITESPACE_CODES or unicodedata.category(char) == "Zs"


def _md_is_punctuation(char: str) -> bool:
    """Whether ``char`` is punctuation or a symbol, as CommonMark defines it."""
    return char != "" and unicodedata.category(char).startswith(("P", "S"))


def _emphasis_can_open(before: str, after: str) -> bool:
    """Whether a ``*``/``**``/``~~`` run between ``before`` and ``after`` can open emphasis."""
    left_flanking = not (
        _md_is_whitespace(after)
        or (_md_is_punctuation(after) and not (_md_is_whitespace(before) or _md_is_punctuation(before)))
    )
    return left_flanking


def _emphasis_can_close(before: str, after: str) -> bool:
    """Whether a ``*``/``**``/``~~`` run between ``before`` and ``after`` can close emphasis."""
    right_flanking = not (
        _md_is_whitespace(before)
        or (_md_is_punctuation(before) and not (_md_is_whitespace(after) or _md_is_punctuation(after)))
    )
    return right_flanking


class _DecorationLayer(NamedTuple):
    """One decoration wrapped around an inline run."""

    md_open: str
    md_close: str
    html_open: str
    html_close: str
    is_emphasis: bool = False


def _decoration_layers(item: TextItem, doc_serializer: Any, kwargs: dict[str, Any]) -> list[_DecorationLayer]:
    """List the decorations ``post_process`` wraps around ``item``, innermost first."""
    params = doc_serializer.params.merge_with_patch(patch=kwargs)
    layers: list[_DecorationLayer] = []
    formatting = item.formatting
    if params.include_formatting and formatting:
        if formatting.bold:
            layers.append(_DecorationLayer("**", "**", "<strong>", "</strong>", is_emphasis=True))
        if formatting.italic:
            layers.append(_DecorationLayer("*", "*", "<em>", "</em>", is_emphasis=True))
        html_fallback = params.formatting_fallback_mode == FormattingFallbackMode.HTML
        if formatting.underline and html_fallback:
            layers.append(_DecorationLayer("<u>", "</u>", "<u>", "</u>"))
        if formatting.strikethrough:
            layers.append(_DecorationLayer("~~", "~~", "<del>", "</del>", is_emphasis=True))
        if html_fallback and formatting.script == Script.SUB:
            layers.append(_DecorationLayer("<sub>", "</sub>", "<sub>", "</sub>"))
        elif html_fallback and formatting.script == Script.SUPER:
            layers.append(_DecorationLayer("<sup>", "</sup>", "<sup>", "</sup>"))
    hyperlink = item.hyperlink
    if params.include_hyperlinks and hyperlink and is_safe_hyperlink(hyperlink_uri(hyperlink)):
        close = f"]({markdown_link_destination(hyperlink)})"
        layers.append(_DecorationLayer("[", close, "[", close))
    return layers


def _single_text_item(part: SerializationResult) -> TextItem | None:
    """Return the text item a part was rendered from, if it is exactly one plain text item."""
    items = {span.item.self_ref: span.item for span in part.spans}
    if len(items) != 1:
        return None
    item = next(iter(items.values()))
    if isinstance(item, TextItem) and not isinstance(item, CodeItem | FormulaItem):
        return item
    return None


def _fix_unrenderable_emphasis(
    parts: list[SerializationResult],
    doc_serializer: Any,
    kwargs: dict[str, Any],
) -> list[str]:
    """Rewrite emphasis that CommonMark cannot parse into equivalent HTML tags.

    A ``*`` delimiter run can open emphasis only when it is left-flanking and close
    it only when it is right-flanking. When a bold or italic run starts or ends with
    punctuation and the neighbouring run is a letter (typical of CJK text, e.g.
    ``この**「契約」**は``), one of the delimiter runs fails that test and the asterisks
    show up as literal text. Such runs are emitted with HTML tags instead
    (``この<strong>「契約」</strong>は``), which render regardless of the neighbours.
    """
    texts = [part.text for part in parts]
    out = list(texts)
    for i, part in enumerate(parts):
        item = _single_text_item(part)
        if item is None or not texts[i].strip():
            continue
        layers = _decoration_layers(item, doc_serializer, kwargs)
        emphasis_idx = [k for k, layer in enumerate(layers) if layer.is_emphasis]
        if not emphasis_idx:
            continue
        text = texts[i]
        lead = text[: len(text) - len(text.lstrip())]
        trail = text[len(text.rstrip()) :]
        body = text.strip()
        opens = "".join(layer.md_open for layer in reversed(layers))
        closes = "".join(layer.md_close for layer in layers)
        if not (body.startswith(opens) and body.endswith(closes)) or len(body) <= len(opens) + len(closes):
            # Unexpected shape (e.g. extra content such as footnotes): leave it alone.
            continue
        core_text = body[len(opens) : len(body) - len(closes)]
        # Literal ``*``/``~`` at the edge of the content merge with the delimiter run
        # (``**`` + ``*star`` -> ``***star``), so the run boundaries are ambiguous: skip.
        markers = {layer.md_open[0] for k, layer in enumerate(layers) if layer.is_emphasis}
        if core_text[0] in markers or core_text[-1] in markers:
            continue

        def _neighbour_before(idx: int) -> str:
            if lead:
                return lead[-1]
            for k in range(idx - 1, -1, -1):
                if out[k]:
                    return out[k][-1]
            return ""

        def _neighbour_after(idx: int) -> str:
            if trail:
                return trail[0]
            for k in range(idx + 1, len(texts)):
                if texts[k]:
                    return texts[k][0]
            return ""

        # Opening side: the outermost emphasis layer and the same-marker emphasis
        # layers directly inside it form one delimiter run.
        outer = emphasis_idx[-1]
        marker = layers[outer].md_open[0]
        run_start = outer
        while run_start - 1 >= 0 and layers[run_start - 1].is_emphasis and layers[run_start - 1].md_open[0] == marker:
            run_start -= 1
        open_run_pos = len("".join(layer.md_open for layer in reversed(layers[outer + 1 :])))
        open_run_len = len("".join(layer.md_open for layer in layers[run_start : outer + 1]))
        after_open = body[open_run_pos + open_run_len : open_run_pos + open_run_len + 1]
        before_open = body[open_run_pos - 1] if open_run_pos > 0 else _neighbour_before(i)
        open_ok = _emphasis_can_open(before_open, after_open)

        # Closing side: the innermost emphasis layer and same-marker emphasis layers
        # directly outside it form one delimiter run.
        inner = emphasis_idx[0]
        marker = layers[inner].md_close[0]
        run_end = inner
        while (
            run_end + 1 < len(layers) and layers[run_end + 1].is_emphasis and layers[run_end + 1].md_close[0] == marker
        ):
            run_end += 1
        close_run_pos = len(body) - len(closes) + len("".join(layer.md_close for layer in layers[:inner]))
        close_run_len = len("".join(layer.md_close for layer in layers[inner : run_end + 1]))
        before_close = body[close_run_pos - 1] if close_run_pos > 0 else ""
        end_pos = close_run_pos + close_run_len
        after_close = body[end_pos] if end_pos < len(body) else _neighbour_after(i)
        close_ok = _emphasis_can_close(before_close, after_close)

        if open_ok and close_ok:
            continue
        core = body[len(opens) : len(body) - len(closes)]
        new_open = "".join(layer.html_open for layer in reversed(layers))
        new_close = "".join(layer.html_close for layer in layers)
        out[i] = f"{lead}{new_open}{core}{new_close}{trail}"
    return out


class MarkdownInlineSerializer(BaseInlineSerializer):
    """Markdown-specific inline group serializer."""

    @override
    def serialize(
        self,
        *,
        item: InlineGroup,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        list_level: int = 0,
        visited: set[str] | None = None,  # refs of visited items
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        my_visited = visited if visited is not None else set()
        parts = doc_serializer.get_parts(
            item=item,
            list_level=list_level,
            is_inline_scope=True,
            visited=my_visited,
            **kwargs,
        )
        # Inline runs carry their own significant whitespace; concatenate faithfully.
        texts = _fix_unrenderable_emphasis(parts, doc_serializer, kwargs)
        text_res = "".join([t for t in texts if t])
        return create_ser_result(text=text_res, span_source=parts)


class MarkdownFallbackSerializer(BaseFallbackSerializer):
    """Markdown-specific fallback serializer."""

    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        # a track is serialized as its captions, its cover (like the image of a picture) and its cues
        if isinstance(item, GroupItem | TrackItem):
            parts = doc_serializer.get_parts(item=item, **kwargs)
            if isinstance(item, TrackItem):
                if item.image is not None and item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
                    params = MarkdownParams(**kwargs)
                    cover_res = MarkdownPictureSerializer()._serialize_image_part(
                        item=item,
                        doc=doc,
                        image_mode=params.image_mode,
                        image_placeholder=params.image_placeholder,
                    )
                    parts = [cover_res, *parts]
                if (cap_res := doc_serializer.serialize_captions(item=item, **kwargs)).text:
                    parts = [cap_res, *parts]
            text_res = "\n\n".join([p.text for p in parts if p.text])
            return create_ser_result(text=text_res, span_source=parts)
        elif isinstance(item, (FieldRegionItem, FieldItem)):
            return create_ser_result()
        else:
            return create_ser_result(
                text="<!-- missing-text -->",
                span_source=item if isinstance(item, DocItem) else [],
            )


class MarkdownDocSerializer(DocSerializer):
    """Markdown-specific document serializer."""

    text_serializer: BaseTextSerializer = MarkdownTextSerializer()
    table_serializer: BaseTableSerializer = MarkdownTableSerializer()
    picture_serializer: BasePictureSerializer = MarkdownPictureSerializer()
    key_value_serializer: BaseKeyValueSerializer = MarkdownKeyValueSerializer()
    form_serializer: BaseFormSerializer = MarkdownFormSerializer()
    fallback_serializer: BaseFallbackSerializer = MarkdownFallbackSerializer()

    list_serializer: BaseListSerializer = MarkdownListSerializer()
    inline_serializer: BaseInlineSerializer = MarkdownInlineSerializer()

    meta_serializer: BaseMetaSerializer = MarkdownMetaSerializer()
    annotation_serializer: BaseAnnotationSerializer = MarkdownAnnotationSerializer()

    params: MarkdownParams = MarkdownParams()

    # `**bold ** tail` renders as literal asterisks in CommonMark.
    hoist_decoration_whitespace: ClassVar[bool] = True

    @override
    def serialize_bold(self, text: str, **kwargs: Any):
        """Apply Markdown-specific bold serialization."""
        return f"**{text}**"

    @override
    def serialize_italic(self, text: str, **kwargs: Any):
        """Apply Markdown-specific italic serialization."""
        return f"*{text}*"

    @override
    def serialize_strikethrough(self, text: str, **kwargs: Any):
        """Apply Markdown-specific strikethrough serialization."""
        return f"~~{text}~~"

    def _fallback_formatting(self, text: str, tag: str, **kwargs: Any) -> str:
        params = self.params.merge_with_patch(patch=kwargs)
        if params.formatting_fallback_mode == FormattingFallbackMode.HTML:
            return f"<{tag}>{text}</{tag}>"
        return text

    @override
    def serialize_underline(self, text: str, **kwargs: Any):
        """Apply Markdown-specific underline serialization."""
        return self._fallback_formatting(text, "u", **kwargs)

    @override
    def serialize_subscript(self, text: str, **kwargs: Any):
        """Apply Markdown-specific subscript serialization."""
        return self._fallback_formatting(text, "sub", **kwargs)

    @override
    def serialize_superscript(self, text: str, **kwargs: Any):
        """Apply Markdown-specific superscript serialization."""
        return self._fallback_formatting(text, "sup", **kwargs)

    @override
    def serialize_hyperlink(
        self,
        text: str,
        hyperlink: AnyUrl | PurePath,
        **kwargs: Any,
    ) -> str:
        """Apply Markdown-specific hyperlink serialization."""
        return f"[{text}]({markdown_link_destination(hyperlink)})"

    @override
    def serialize_footnotes(
        self,
        item: FloatingItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's footnotes, one paragraph each."""
        return super().serialize_footnotes(item=item, **{**kwargs, "caption_delim": "\n\n"})

    @classmethod
    def _escape_underscores(cls, text: str):
        """Escape underscores but leave them intact in the URL.."""
        # Firstly, identify all the URL patterns.
        url_pattern = r"!\[.*?\]\((.*?)\)"

        parts = []
        last_end = 0

        for match in re.finditer(url_pattern, text):
            # Text to add before the URL (needs to be escaped)
            before_url = text[last_end : match.start()]
            parts.append(re.sub(r"(?<!\\)_", r"\_", before_url))

            # Add the full URL part (do not escape)
            parts.append(match.group(0))
            last_end = match.end()

        # Add the final part of the text (which needs to be escaped)
        if last_end < len(text):
            parts.append(re.sub(r"(?<!\\)_", r"\_", text[last_end:]))

        return "".join(parts)
        # return text.replace("_", r"\_")

    def post_process(
        self,
        text: str,
        *,
        escape_html: bool | None = None,
        escape_underscores: bool | None = None,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | PurePath | None = None,
        **kwargs: Any,
    ) -> str:
        """Apply some text post-processing steps."""
        res = text
        params = self.params.merge_with_patch(patch=kwargs)
        escape_underscores = params.escape_underscores if escape_underscores is None else escape_underscores
        escape_html = params.escape_html if escape_html is None else escape_html
        if escape_underscores:
            res = self._escape_underscores(text)
        if escape_html:
            res = html.escape(res, quote=False)
        res = super().post_process(
            text=res,
            formatting=formatting,
            hyperlink=hyperlink,
            **kwargs,
        )
        return res

    @override
    def serialize_doc(
        self,
        *,
        parts: list[SerializationResult],
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a document out of its parts."""
        text_res = "\n\n".join([p.text for p in parts if p.text])
        if self.requires_page_break():
            page_sep = self.params.page_break_placeholder or ""
            for full_match, _, _ in self._get_page_breaks(text=text_res):
                text_res = text_res.replace(full_match, page_sep)

        return create_ser_result(text=text_res, span_source=parts)

    @override
    def requires_page_break(self) -> bool:
        """Whether to add page breaks."""
        return self.params.page_break_placeholder is not None

    @override
    def serialize(
        self,
        *,
        item: NodeItem | None = None,
        list_level: int = 0,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a given node."""
        return super().serialize(
            item=item,
            list_level=list_level,
            is_inline_scope=is_inline_scope,
            visited=visited,
            **(dict(delim="\n\n") | kwargs),
        )
