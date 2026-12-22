"""Define classes for AsciiDoc serialization.

The output targets [Asciidoctor](https://asciidoctor.org) and follows the
structure of the Markdown serializer:

- the first title becomes the document title (``= Title``) and the other titles
  become discrete headings; section headers become sections (``==`` and deeper),
  with levels clamped so that a section never skips a level
- lists use ``*`` and ``.`` markers repeated to the nesting depth, with a
  ``[start=N]`` attribute for an ordered list that does not start at 1, and list
  continuations (``+``) for the blocks of a list item
- tables use ``|===`` with one cell per line, a header row, ``h`` cells for the
  other header cells and ``2+|``, ``.2+|`` and ``2.3+|`` for spanning cells
- pictures follow `ImageRefMode`: a placeholder comment, an ``image::`` macro
  with the image reference, or an ``image::`` macro with an embedded data URI
- code becomes ``[source,lang]`` listing blocks, and formulas become ``stem:[...]``
  and ``[stem]`` blocks, with a ``:stem: latexmath`` header attribute
- text is escaped, so that characters with an AsciiDoc meaning stay literal

Not supported (rendered as in the Markdown serializer): key-value and form items
are emitted as placeholder comments, and nested tables are flattened to text.
Lists deeper than five levels keep the marker of the fifth level.
"""

import re
from pathlib import PurePath
from typing import Any, ClassVar, Final

from pydantic import AnyUrl, BaseModel, Field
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
)
from docling_core.transforms.serializer.markdown import (
    _collect_subtree_text,
    _count_header_rows,
    _mark_subtree_visited,
)
from docling_core.types.doc import (
    BaseMeta,
    CodeItem,
    CodeLanguageLabel,
    ContentLayer,
    DescriptionAnnotation,
    DescriptionMetaField,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    FieldItem,
    FieldRegionItem,
    FloatingItem,
    Formatting,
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
    RichTableCell,
    SectionHeaderItem,
    SummaryMetaField,
    TableData,
    TableItem,
    TabularChartMetaField,
    TextItem,
    TitleItem,
    TopicsMetaField,
    TrackItem,
)

MAX_SECTION_LEVEL: Final = 5
"""The deepest section level Asciidoctor supports (``======``)."""

MAX_LIST_DEPTH: Final = 5
"""The deepest list level that has its own marker (``*****`` or ``.....``)."""

_FORMATTING_MARKS: Final = frozenset("*_`#+")
"""Characters that delimit constrained and unconstrained formatting or passthroughs."""

_ALWAYS_ESCAPED: Final = frozenset("^~")
"""Characters that delimit superscript and subscript text, which can start anywhere."""

_ATTRIBUTE_REFERENCE_RE: Final = re.compile(r"\{(?:\w[\w-]*|(?:set|counter2?):[^}\n]+?)\\?\}")
"""Matches an attribute reference such as ``{name}``, which Asciidoctor replaces."""

_INLINE_MACRO_RE: Final = re.compile(
    r"\b(?:link|mailto|image|icon|footnote|footnoteref|kbd|btn|menu|pass|stem|latexmath|asciimath"
    r"|xref|anchor|indexterm2?):(?=[^\s\[]*\[)"
)
"""Matches the name of an inline macro followed by a target and an attribute list."""

_DESCRIPTION_LIST_DELIM_RE: Final = re.compile(r"(?:::+|;;)(?=\s|$)")
"""Matches the delimiter that turns a line into a description list term."""

_BLOCK_LINE_START_RE: Final = re.compile(
    r"^(?:[ \t]"  # literal paragraph
    r"|=+[ \t]|={4,}[ \t]*$"  # section title, example block
    r"|-[ \t]|-{2,}[ \t]*$"  # list item, open or listing block
    r"|\.\.?[^ \t.]|\.{1,5}[ \t]|\.{4,}[ \t]*$"  # block title, list item, literal block
    r"|\d+\.[ \t]|[a-zA-Z]\.[ \t]|[ivxIVX]+\)[ \t]|<(?:\d+|\.)>"  # list item, callout
    r"|\[.*\][ \t]*$|//|:!?\w[\w-]*!?:(?:[ \t]|$)"  # attribute list, comment, attribute entry
    r"|[|,:!]={3,}|'{3,}[ \t]*$|>(?:[ \t]|$)"  # table, thematic break, quote
    r"|(?:NOTE|TIP|IMPORTANT|WARNING|CAUTION):[ \t]|\w[\w-]*::\S*\[.*\][ \t]*$)"  # admonition, block macro
)
"""Matches a line start that Asciidoctor reads as block syntax.

That is a section title, a list item, a block title, an attribute list or entry, a
comment, a block delimiter, an admonition paragraph, a literal (indented) paragraph,
or a block macro or preprocessor directive.
"""

_LIST_BLOCK_RE: Final = re.compile(r"^(?:\[start=\d+\]\n)?(?:\*{1,5}|\.{1,5}) ")
"""Matches the start of a serialized list."""

_PASS_OR_STEM_MACRO_RE: Final = re.compile(r"(?:pass:[a-z,]*|stem:)\[(?:\\.|[^\]\\])*\]")
"""Matches an inline pass or stem macro, whose closing bracket must stay unescaped."""


def _is_word_char(char: str) -> bool:
    return char.isalnum()


def _escape_inline(text: str) -> str:
    """Escape the characters of a text run that Asciidoctor would read as inline markup.

    A formatting mark (``*``, ``_``, ``` ` ```, ``#``, ``+``) is kept as it is when it
    sits between two letters or digits, where it can neither open nor close
    constrained formatting, and is otherwise wrapped in a ``pass:[]`` macro, as are
    ``^`` and ``~``. Backslashes become ``{backslash}``. Attribute references, inline
    macros, anchors, cross references, index terms, character references and
    description list delimiters are neutralized as well.

    Typographic replacements (``--``, ``...``, ``(C)``, ``->``) are left alone: they
    only change how the text is typeset.

    Args:
        text: The raw text of a run.

    Returns:
        The escaped text.
    """
    if not text:
        return text
    out: list[str] = []
    pending: list[str] = []  # a run of characters to wrap in one pass macro

    def flush() -> None:
        if pending:
            out.append(f"pass:[{''.join(pending)}]")
            pending.clear()

    macro_colons = {m.end() - 1 for m in _INLINE_MACRO_RE.finditer(text)}
    attr_refs = {m.start() for m in _ATTRIBUTE_REFERENCE_RE.finditer(text)}
    dlist_delims = {m.start(): m.end() for m in _DESCRIPTION_LIST_DELIM_RE.finditer(text)}
    n = len(text)
    i = 0
    while i < n:
        char = text[i]
        prev = text[i - 1] if i > 0 else ""
        nxt = text[i + 1] if i + 1 < n else ""
        if char in _FORMATTING_MARKS:
            if _is_word_char(prev) and _is_word_char(nxt):
                flush()
                out.append(char)
            else:
                pending.append(char)
            i += 1
            continue
        if char in _ALWAYS_ESCAPED:
            pending.append(char)
            i += 1
            continue
        flush()
        if i in macro_colons:  # the colon after the name of an inline macro
            out.append("pass:[:]")
        elif char == "\\":
            out.append("{backslash}")
        elif char == "{" and i in attr_refs:
            out.append("pass:[{]")
        elif char == "[" and nxt == "[":
            out.append("pass:[[]")
        elif char == "(" and nxt == "(":
            out.append("pass:[(]")
        elif char == "<" and nxt == "<":
            out.append("pass:c[<]")
        elif char == "&" and re.match(r"&(?:[a-zA-Z][a-zA-Z]+\d{0,2}|#\d{2,6}|#x[\da-fA-F]{2,5});", text[i:]):
            out.append("pass:c[&]")
        elif i in dlist_delims:
            end = dlist_delims[i]
            delim = text[i:end]
            out.append(delim.replace("::", "{two-colons}").replace(";;", "{two-semicolons}"))
            i = end
            continue
        else:
            out.append(char)
        i += 1
    flush()
    return "".join(out)


def _escape_block_lines(text: str) -> str:
    """Prefix ``{empty}`` to every line that Asciidoctor would read as block syntax.

    Args:
        text: An inline-escaped paragraph, possibly spanning several lines.

    Returns:
        The text, with each line read as paragraph text.
    """
    return "\n".join(f"{{empty}}{line}" if _BLOCK_LINE_START_RE.match(line) else line for line in text.split("\n"))


def _hard_line_breaks(text: str, *, keep_paragraphs: bool) -> str:
    """Turn the newlines of a text into AsciiDoc hard line breaks (`` +``).

    Args:
        text: The text to process.
        keep_paragraphs: Whether a blank line stays a paragraph break. When ``False``,
            blank lines are dropped, as in a list item, where they would end the item.

    Returns:
        The text with hard line breaks.
    """
    if "\n" not in text:
        return text
    blocks: list[list[str]] = [[]]
    for line in text.split("\n"):
        if line.strip():
            # a literal ` +` is escaped, so a line that ends with one already has its break
            blocks[-1].append(line[:-2] if line.endswith(" +") else line)
        elif keep_paragraphs and blocks[-1]:
            blocks.append([])
    return "\n\n".join(" +\n".join(block) for block in blocks if block)


def _delimited_block(text: str, char: str) -> str:
    """Wrap text in a delimited block whose delimiter no line of the text matches."""
    delim = char * 4
    lines = {line.rstrip() for line in text.split("\n")}
    while delim in lines:
        delim += char
    return f"{delim}\n{text}\n{delim}"


def _macro_content(text: str) -> str:
    """Escape the closing brackets of the content of a ``stem:[]`` or ``pass:[]`` macro."""
    res = text.replace("]", r"\]")
    # a backslash before the closing bracket would escape it
    return f"{res} " if res.endswith("\\") else res


def _inline_code(text: str) -> str:
    """Render text as an inline literal monospace span."""
    if text and text == text.strip() and not any(c in text for c in "+`\n"):
        return f"``+{text}+``"
    return f"``pass:c[{_macro_content(text)}]``"


def _block_title(text: str) -> str:
    """Render text as a block title line (``.Title``)."""
    title = " ".join(text.split())
    if title.startswith("."):
        title = f"{{empty}}{title}"
    return f".{title}"


def _is_list_block(part: SerializationResult) -> bool:
    return bool(_LIST_BLOCK_RE.match(part.text))


def _part_parent(part: SerializationResult) -> str | None:
    if part.spans and part.spans[0].item.parent is not None:
        return part.spans[0].item.parent.cref
    return None


def _join_blocks(parts: list[SerializationResult]) -> str:
    """Join blocks with blank lines, keeping adjacent lists apart.

    Blank lines do not end an AsciiDoc list, so a list that directly follows another
    list would merge into it, or nest in it. A ``//-`` line comment between them
    keeps them apart. Checkboxes of the same parent are left to merge into a checklist.
    """
    texts: list[str] = []
    prev: SerializationResult | None = None
    for part in parts:
        if not part.text:
            continue
        if (
            prev is not None
            and _is_list_block(prev)
            and _is_list_block(part)
            and (_part_parent(prev) != _part_parent(part) or _part_parent(part) is None)
        ):
            texts.append("//-")
        texts.append(part.text)
        prev = part
    return "\n\n".join(texts)


def _is_comment_block(text: str) -> bool:
    return all(line.startswith("//") for line in text.split("\n"))


def _in_list(item: NodeItem, doc: DoclingDocument) -> bool:
    """Whether the item is nested in a list, where AsciiDoc has no sections."""
    node = item
    while node.parent is not None:
        node = node.parent.resolve(doc)
        if isinstance(node, ListGroup | ListItem):
            return True
    return False


def _list_depth(item: NodeItem, doc: DoclingDocument) -> int:
    """Count the lists that contain the item, the list it belongs to included."""
    depth = 0
    node = item
    while node.parent is not None:
        node = node.parent.resolve(doc)
        if isinstance(node, ListGroup):
            depth += 1
    return max(depth, 1)


def _list_marker(group: ListGroup | None, depth: int, doc: DoclingDocument) -> str:
    enumerated = group is not None and group.first_item_is_enumerated(doc)
    return ("." if enumerated else "*") * min(depth, MAX_LIST_DEPTH)


def _list_start(group: ListGroup, doc: DoclingDocument) -> int | None:
    """Return the number of the first item of an ordered list, if it is not 1."""
    if not group.first_item_is_enumerated(doc):
        return None
    first = group.children[0].resolve(doc)
    if isinstance(first, ListItem) and (match := re.match(r"\s*(\d+)", first.marker)):
        start = int(match.group(1))
        return start if start != 1 else None
    return None


class AsciiDocParams(CommonParams):
    """AsciiDoc-specific serialization parameters."""

    layers: set[ContentLayer] = {ContentLayer.BODY}
    image_mode: ImageRefMode = ImageRefMode.PLACEHOLDER
    image_placeholder: str = Field(
        default="// image",
        description="AsciiDoc emitted in place of an image when image_mode is PLACEHOLDER.",
    )
    enable_chart_tables: bool = Field(
        default=True,
        description="Render the data of tabular charts as a table after the picture.",
    )
    page_break_placeholder: str | None = Field(
        default=None,
        description="AsciiDoc emitted at every page break; '<<<' is the AsciiDoc page break. None omits page breaks.",
        examples=["<<<"],
    )
    escape_special_chars: bool = Field(
        default=True,
        description="Escape the characters that AsciiDoc would read as markup, so that text stays literal.",
    )
    mark_meta: bool = Field(default=False, description="Mark meta sections.")
    include_annotations: bool = Field(
        default=True,
        description="Include legacy annotations. Has no effect on meta-based output.",
        deprecated="Setting this to False only suppresses legacy `annotations`; use `blocked_meta_names` to suppress specific meta fields.",
    )
    include_picture_classification: bool = Field(
        default=True,
        description="Include the picture classification prediction (the image's predicted class).",
    )


def _escape_paragraph(text: str, params: AsciiDocParams) -> str:
    """Escape a text that is not processed by `post_process`, such as meta or annotation text."""
    if not params.escape_special_chars:
        return text
    return _escape_block_lines(_hard_line_breaks(_escape_inline(text), keep_paragraphs=True))


class AsciiDocTextSerializer(BaseModel, BaseTextSerializer):
    """AsciiDoc-specific text item serializer."""

    @override
    def serialize(
        self,
        *,
        item: TextItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        is_inline_scope: bool = False,
        in_table_cell: bool = False,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the passed text item to AsciiDoc.

        Args:
            item: The text item to serialize.
            doc_serializer: The parent document serializer.
            doc: The document the item belongs to.
            is_inline_scope: Whether the item is a run of an inline group.
            in_table_cell: Whether the item is rendered inside a table cell, where
                headings are rendered as plain text.
            visited: Set of already-visited item refs.
            **kwargs: Additional keyword arguments forwarded to ``AsciiDocParams``.

        Returns:
            The serialization result containing the rendered AsciiDoc text.
        """
        my_visited = visited if visited is not None else set()
        params = AsciiDocParams(**kwargs)
        res_parts: list[SerializationResult] = []
        escape = params.escape_special_chars

        child_group = self._inline_content_group(item, doc)
        if child_group is not None:
            text = doc_serializer.serialize(item=child_group, visited=my_visited, **kwargs).text
        elif isinstance(item, CodeItem | FormulaItem):
            text = item.text
        else:
            text = doc_serializer.post_process(
                text=item.text,
                formatting=item.formatting,
                hyperlink=item.hyperlink,
                **kwargs,
            )

        if isinstance(item, TitleItem | SectionHeaderItem):
            text_part = self._format_heading(
                " ".join(text.replace(" +\n", "\n").split()),
                item=item,
                doc_serializer=doc_serializer,
                doc=doc,
                in_table_cell=in_table_cell,
            )
        elif isinstance(item, ListItem):
            text_part = self._format_list_item(text, item=item, doc=doc, escape=escape)
        elif isinstance(item, CodeItem):
            if is_inline_scope or (params.include_hyperlinks and item.hyperlink):
                # inline code and hyperlinked code are rendered as a monospace span
                text_part = self._decorate(_inline_code(text), item=item, doc_serializer=doc_serializer, **kwargs)
            else:
                lang = item.code_language.value.lower() if item.code_language != CodeLanguageLabel.UNKNOWN else ""
                block = _delimited_block(text, "-")
                text_part = f"[source,{lang}]\n{block}" if lang else block
        elif isinstance(item, FormulaItem):
            if text and (is_inline_scope or (params.include_hyperlinks and item.hyperlink)):
                text_part = self._decorate(
                    f"stem:[{_macro_content(text)}]", item=item, doc_serializer=doc_serializer, **kwargs
                )
            elif text:
                text_part = f"[stem]\n{_delimited_block(text, '+')}"
            elif item.orig and not is_inline_scope:
                text_part = "// formula-not-decoded"
            else:
                text_part = ""
        else:
            is_checkbox = item.label in (DocItemLabel.CHECKBOX_SELECTED, DocItemLabel.CHECKBOX_UNSELECTED)
            # a checkbox is a checklist item, in which a blank line would end the item
            text_part = _hard_line_breaks(text, keep_paragraphs=not (is_inline_scope or is_checkbox))
            if escape and not is_inline_scope:
                text_part = _escape_block_lines(text_part.strip() if is_checkbox else text_part)
            if is_checkbox:
                box = "[x]" if item.label == DocItemLabel.CHECKBOX_SELECTED else "[ ]"
                text_part = f"* {box} {text_part.strip() or '{empty}'}"

        if text_part:
            res_parts.append(create_ser_result(text=text_part, span_source=item))

        if isinstance(item, ListItem):
            res_parts.extend(
                self._serialize_list_continuations(
                    item=item,
                    doc_serializer=doc_serializer,
                    doc=doc,
                    visited=my_visited,
                    **kwargs,
                )
            )
            text = res_parts[0].text if res_parts else ""
            for part in res_parts[1:]:
                if _is_list_block(part) or _is_comment_block(part.text):
                    text += f"\n{part.text}"
                elif "\n\n" in part.text and "--" not in part.text.split("\n"):
                    text += f"\n+\n--\n{part.text}\n--"
                else:
                    text += f"\n+\n{part.text}"
            return create_ser_result(text=text, span_source=res_parts)

        if isinstance(item, FloatingItem):
            cap_res = doc_serializer.serialize_captions(item=item, **kwargs)
            if cap_res.text:
                res_parts.append(cap_res)
            ftn_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
            if ftn_res.text:
                res_parts.append(ftn_res)

        sep = " " if is_inline_scope else "\n\n"
        return create_ser_result(text=sep.join(r.text for r in res_parts), span_source=res_parts)

    @staticmethod
    def _decorate(text: str, *, item: TextItem, doc_serializer: BaseDocSerializer, **kwargs: Any) -> str:
        """Apply the formatting and hyperlink of an item to already rendered markup."""
        return doc_serializer.post_process(
            text=text,
            formatting=item.formatting,
            hyperlink=item.hyperlink,
            **{**kwargs, "escape_special_chars": False},
        )

    @staticmethod
    def _inline_content_group(item: TextItem, doc: DoclingDocument) -> InlineGroup | None:
        """Return the inline group that holds the text of an item with empty text.

        For a list item the group only has to be the first child, because continuation
        blocks can follow it.
        """
        if isinstance(item, ListItem) and item.text == "" and item.children:
            first_child = item.children[0].resolve(doc)
            return first_child if isinstance(first_child, InlineGroup) else None
        return get_inline_content_group(item, doc)

    def _format_heading(
        self,
        text: str,
        *,
        item: TitleItem | SectionHeaderItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        in_table_cell: bool = False,
    ) -> str:
        """Format a title or section header as an AsciiDoc heading.

        The first title of a serialized document becomes the document title, which the
        document serializer places in the header. A section header becomes a section
        whose level is clamped to one below the previous section. Inside a list, a
        heading becomes a discrete heading, as AsciiDoc has no sections there; inside a
        table cell, it becomes plain text.
        """
        if in_table_cell:
            return text
        if isinstance(item, TitleItem):
            if not _in_list(item, doc) and isinstance(doc_serializer, AsciiDocDocSerializer):
                if doc_serializer._claim_title(text):
                    return ""
                if not doc_serializer._collecting_title:
                    return f"= {text}"
            return f"[discrete]\n= {text}"
        if _in_list(item, doc):
            return f"[discrete]\n{'=' * (min(item.level, MAX_SECTION_LEVEL) + 1)} {text}"
        level = (
            doc_serializer._next_section_level(item.level)
            if isinstance(doc_serializer, AsciiDocDocSerializer)
            else min(item.level, MAX_SECTION_LEVEL)
        )
        return f"{'=' * (level + 1)} {text}"

    @staticmethod
    def _format_list_item(text: str, *, item: ListItem, doc: DoclingDocument, escape: bool) -> str:
        """Format the text of a list item with the marker of its list and depth."""
        group = item.parent.resolve(doc) if item.parent is not None else None
        marker = _list_marker(group if isinstance(group, ListGroup) else None, _list_depth(item, doc), doc)
        content = _hard_line_breaks(text.strip(), keep_paragraphs=False)
        if escape:
            content = _escape_block_lines(content)
        return f"{marker} {content or '{empty}'}"

    def _serialize_list_continuations(
        self,
        *,
        item: ListItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        visited: set[str],
        **kwargs: Any,
    ) -> list[SerializationResult]:
        """Serialize the block children of a list item."""
        # an item whose children are only sub-lists is left to the list serializer
        if all(c.cref in visited or isinstance(c.resolve(doc), ListGroup) for c in item.children):
            return []
        return [p for p in doc_serializer.get_parts(item=item, visited=visited, **kwargs) if p.text]


class AsciiDocMetaSerializer(BaseModel, BaseMetaSerializer):
    """AsciiDoc-specific meta serializer."""

    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's meta, one paragraph per field."""
        params = AsciiDocParams(**kwargs)
        texts: list[str] = []
        if item.meta:
            for key in [*item.meta.__class__.model_fields, *item.meta.get_custom_part()]:
                if (params.allowed_meta_names is None or key in params.allowed_meta_names) and (
                    key not in params.blocked_meta_names
                ):
                    if txt := self._serialize_meta_field(item.meta, key, params):
                        texts.append(txt)
        return create_ser_result(
            text="\n\n".join(texts),
            span_source=item if isinstance(item, DocItem) else [],
        )

    def _serialize_meta_field(self, meta: BaseMeta, name: str, params: AsciiDocParams) -> str | None:
        if (field_val := getattr(meta, name)) is None:
            return None
        if isinstance(field_val, SummaryMetaField | DescriptionMetaField):
            txt = field_val.text
        elif isinstance(field_val, KeywordsMetaField | TopicsMetaField):
            txt = ", ".join(field_val.values)
        elif isinstance(field_val, PictureClassificationMetaField):
            if not params.include_picture_classification:
                return None
            txt = self._humanize_text(field_val.get_main_prediction().class_name)
        elif isinstance(field_val, MoleculeMetaField):
            txt = field_val.smi
        elif isinstance(field_val, TabularChartMetaField):
            # rendered as a table, not as text
            return _chart_table(field_val.chart_data) or None
        elif tmp := str(field_val or ""):
            txt = tmp
        else:
            return None
        if not txt:
            return None
        if params.mark_meta:
            txt = f"[{self._humanize_text(name, title=True)}] {txt}"
        return _escape_paragraph(txt, params)


class AsciiDocAnnotationSerializer(BaseModel, BaseAnnotationSerializer):
    """AsciiDoc-specific annotation serializer."""

    @override
    def serialize(
        self,
        *,
        item: DocItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's annotations, one paragraph each."""
        params = AsciiDocParams(**kwargs)
        texts: list[str] = []
        for ann in item.get_annotations():
            if isinstance(ann, PictureClassificationData) and not params.include_picture_classification:
                continue
            if isinstance(ann, PictureClassificationData | DescriptionAnnotation | PictureMoleculeData):
                if ann_text := _get_annotation_text(ann):
                    texts.append(_escape_paragraph(ann_text, params))
        return create_ser_result(text="\n\n".join(texts), span_source=item)


def _chart_table(data: TableData) -> str:
    """Render the data of a tabular chart as an AsciiDoc table."""
    temp_doc = DoclingDocument(name="temp")
    temp_table = temp_doc.add_table(data=data)
    return AsciiDocDocSerializer(doc=temp_doc).serialize(item=temp_table).text


class AsciiDocTableSerializer(BaseTableSerializer):
    """AsciiDoc-specific table item serializer.

    The table is written with one cell per line, so that the number of columns comes
    from the ``cols`` attribute. The column header rows are resolved as in the Markdown
    serializer: the first of them is the AsciiDoc header row, and the cells of the
    others, like row headers, get the ``h`` (header) style. A spanning cell is written
    once, with a ``2+``, ``.2+`` or ``2.3+`` span, and a cell with block content (a
    rich cell holding a list, for instance) gets the ``a`` (AsciiDoc) style.
    """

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
        params = AsciiDocParams(**kwargs)
        if kwargs.get("_nested_in_table"):
            visited: set[str] = kwargs.get("visited") or set()
            _mark_subtree_visited(item, doc, visited)
            text = _collect_subtree_text(item, doc, doc_serializer.get_excluded_refs(**kwargs))
            return create_ser_result(
                text=_escape_inline(text) if params.escape_special_chars else text,
                span_source=item,
            )

        res_parts: list[SerializationResult] = []
        cap_res = doc_serializer.serialize_captions(item=item, **kwargs)
        table_text = ""

        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            if _should_use_legacy_annotations(params=params, item=item):
                ann_res = doc_serializer.serialize_annotations(item=item, **kwargs)
                if ann_res.text:
                    res_parts.append(ann_res)
            table_text = self._serialize_table(item=item, doc_serializer=doc_serializer, doc=doc, **kwargs)

        if table_text:
            if cap_res.text:
                table_text = f"{_block_title(cap_res.text)}\n{table_text}"
            res_parts.append(
                create_ser_result(text=table_text, span_source=[create_ser_result(span_source=item), cap_res])
            )
        elif cap_res.text:
            res_parts.insert(0, cap_res)

        ftn_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
        if ftn_res.text:
            res_parts.append(ftn_res)

        return create_ser_result(text="\n\n".join(r.text for r in res_parts if r.text), span_source=res_parts)

    def _serialize_table(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> str:
        """Render the cells of the table as an AsciiDoc table block."""
        params = AsciiDocParams(**kwargs)
        grid = item.data.grid
        num_rows = len(grid)
        num_cols = len(grid[0]) if grid else 0
        if num_rows == 0 or num_cols == 0:
            return ""
        num_headers = _count_header_rows(item)
        covered: set[tuple[int, int]] = set()
        lines: list[str] = []
        for r, row in enumerate(grid):
            for c, cell in enumerate(row):
                if (r, c) in covered:
                    continue
                col_span = 1
                while c + col_span < num_cols and grid[r][c + col_span] is cell:
                    col_span += 1
                row_span = 1
                while r + row_span < num_rows and all(grid[r + row_span][c + k] is cell for k in range(col_span)):
                    row_span += 1
                covered.update((r + i, c + k) for i in range(row_span) for k in range(col_span))

                style = ""
                if isinstance(cell, RichTableCell):
                    inner_kwargs = {**kwargs, "_nested_in_table": True, "in_table_cell": True}
                    content = doc_serializer.serialize(item=cell.ref.resolve(doc=doc), **inner_kwargs).text
                    if "\n" in content.strip():
                        style = "a"
                else:
                    content = " ".join((cell.text or "").split())
                    if params.escape_special_chars:
                        content = _escape_inline(content)
                if not style and ((r >= 1 and r < num_headers) or (cell.column_header and r > 0) or cell.row_header):
                    style = "h"

                span = ""
                if col_span > 1:
                    span += str(col_span)
                if row_span > 1:
                    span += f".{row_span}"
                if span:
                    span += "+"
                content = content.replace("|", r"\|")
                lines.append(f"{span}{style}|{content}" if content else f"{span}{style}|")
        options = "%header," if num_headers >= 1 else ""
        return f'[{options}cols="{num_cols}*"]\n|===\n' + "\n".join(lines) + "\n|==="


class AsciiDocPictureSerializer(BasePictureSerializer):
    """AsciiDoc-specific picture item serializer."""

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
        params = AsciiDocParams(**kwargs)
        res_parts: list[SerializationResult] = []
        cap_res = doc_serializer.serialize_captions(item=item, **kwargs)
        img_text = ""

        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            if _should_use_legacy_annotations(params=params, item=item):
                ann_res = doc_serializer.serialize_annotations(item=item, **kwargs)
                if ann_res.text:
                    res_parts.append(ann_res)
            img_text = self._serialize_image_part(
                item=item,
                doc=doc,
                image_mode=params.image_mode,
                image_placeholder=params.image_placeholder,
            ).text

        if img_text.startswith("image::") and cap_res.text:
            # the caption becomes the title of the image block
            img_text = f"{_block_title(cap_res.text)}\n{img_text}"
        elif cap_res.text:
            res_parts.insert(0, cap_res)
        if img_text:
            res_parts.append(
                create_ser_result(text=img_text, span_source=[create_ser_result(span_source=item), cap_res])
            )

        if params.enable_chart_tables and _should_use_legacy_annotations(
            params=params,
            item=item,
            kind=PictureTabularChartData.model_fields["kind"].default,
        ):
            charts = [ann for ann in item.__dict__.get("annotations", []) if isinstance(ann, PictureTabularChartData)]
            if charts and (chart_text := _chart_table(charts[0].chart_data)):
                res_parts.append(create_ser_result(text=chart_text, span_source=item))

        ftn_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
        if ftn_res.text:
            res_parts.append(ftn_res)

        return create_ser_result(text="\n\n".join(r.text for r in res_parts if r.text), span_source=res_parts)

    def _serialize_image_part(
        self,
        item: FloatingItem,
        doc: DoclingDocument,
        image_mode: ImageRefMode,
        image_placeholder: str,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the image of a picture, or the cover of a track, by the image mode."""
        error_response = "// image not available: use `PdfPipelineOptions(generate_picture_images=True)`"
        if image_mode == ImageRefMode.EMBEDDED:
            if (
                isinstance(item.image, ImageRef)
                and isinstance(item.image.uri, AnyUrl)
                and item.image.uri.scheme == "data"
            ):
                text = f"image::{item.image.uri}[Image]"
            elif (img := item.get_image(doc=doc)) is not None:
                text = f"image::data:image/png;base64,{item._image_to_base64(img)}[Image]"
            else:
                text = error_response
        elif image_mode == ImageRefMode.REFERENCED:
            if not isinstance(item.image, ImageRef) or (
                isinstance(item.image.uri, AnyUrl) and item.image.uri.scheme == "data"
            ):
                text = image_placeholder
            else:
                text = f"image::{_escape_uri_path(item.image.uri)}[Image]"
        else:
            text = image_placeholder
        return create_ser_result(text=text, span_source=item)


class AsciiDocKeyValueSerializer(BaseKeyValueSerializer):
    """AsciiDoc-specific key-value item serializer."""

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
        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            return create_ser_result(text="// missing-key-value-item", span_source=item)
        return create_ser_result()


class AsciiDocFormSerializer(BaseFormSerializer):
    """AsciiDoc-specific form item serializer."""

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
        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            return create_ser_result(text="// missing-form-item", span_source=item)
        return create_ser_result()


class AsciiDocListSerializer(BaseModel, BaseListSerializer):
    """AsciiDoc-specific list serializer.

    Each list item carries the marker of its depth, so the list only joins its items.
    """

    @override
    def serialize(
        self,
        *,
        item: ListGroup,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        list_level: int = 0,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        my_visited = visited if visited is not None else set()
        parts = doc_serializer.get_parts(
            item=item,
            list_level=list_level + 1,
            is_inline_scope=is_inline_scope,
            visited=my_visited,
            **kwargs,
        )
        my_parts: list[SerializationResult] = []
        for p in parts:
            if (
                my_parts
                and p.text
                and p.spans
                and p.spans[0].item.parent
                and isinstance(p.spans[0].item.parent.resolve(doc), InlineGroup)
            ):
                # a run of an inline group continues the item before it
                my_parts[-1].text += p.text
                my_parts[-1].spans.extend(p.spans)
            else:
                my_parts.append(p)

        text_res = ""
        item_seen = False
        for i, part in enumerate(my_parts):
            text = part.text
            if not item_seen and not isinstance(part, _PageBreakSerResult) and _is_list_block(part):
                if self._is_child_sublist(part=part, item=item, doc=doc):
                    # AsciiDoc has no sub-list without a parent item: hang it on an empty item
                    marker = _list_marker(item, _list_depth(item.children[0].resolve(doc), doc), doc)
                    text = f"{marker} {{empty}}\n{text}"
            if i:
                text_res += (
                    "\n\n"
                    if isinstance(part, _PageBreakSerResult) or isinstance(my_parts[i - 1], _PageBreakSerResult)
                    else "\n"
                )
            text_res += text
            if not isinstance(part, _PageBreakSerResult):
                item_seen = True
        if text_res and (start := _list_start(item, doc)) is not None:
            text_res = f"[start={start}]\n{text_res}"
        return create_ser_result(text=text_res, span_source=my_parts)

    @staticmethod
    def _is_child_sublist(*, part: SerializationResult, item: ListGroup, doc: DoclingDocument) -> bool:
        """Whether ``part`` was serialized from a sub-list that is a child of ``item``."""
        if not part.spans:
            return False
        node: NodeItem = part.spans[0].item
        while node.parent is not None:
            parent = node.parent.resolve(doc)
            if parent.self_ref == item.self_ref:
                return isinstance(node, ListGroup)
            node = parent
        return False


class AsciiDocInlineSerializer(BaseInlineSerializer):
    """AsciiDoc-specific inline group serializer."""

    @override
    def serialize(
        self,
        *,
        item: InlineGroup,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        list_level: int = 0,
        visited: set[str] | None = None,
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
        return create_ser_result(text="".join(p.text for p in parts if p.text), span_source=parts)


class AsciiDocFallbackSerializer(BaseFallbackSerializer):
    """AsciiDoc-specific fallback serializer."""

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
        if isinstance(item, GroupItem | TrackItem):
            parts = doc_serializer.get_parts(item=item, **kwargs)
            if isinstance(item, TrackItem):
                if item.image is not None and item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
                    params = AsciiDocParams(**kwargs)
                    cover_res = AsciiDocPictureSerializer()._serialize_image_part(
                        item=item,
                        doc=doc,
                        image_mode=params.image_mode,
                        image_placeholder=params.image_placeholder,
                    )
                    parts = [cover_res, *parts]
                if (cap_res := doc_serializer.serialize_captions(item=item, **kwargs)).text:
                    parts = [cap_res, *parts]
            return create_ser_result(text=_join_blocks(parts), span_source=parts)
        elif isinstance(item, FieldRegionItem | FieldItem):
            return create_ser_result()
        return create_ser_result(
            text="// missing-text",
            span_source=item if isinstance(item, DocItem) else [],
        )


class AsciiDocDocSerializer(DocSerializer):
    """AsciiDoc-specific document serializer."""

    text_serializer: BaseTextSerializer = AsciiDocTextSerializer()
    table_serializer: BaseTableSerializer = AsciiDocTableSerializer()
    picture_serializer: BasePictureSerializer = AsciiDocPictureSerializer()
    key_value_serializer: BaseKeyValueSerializer = AsciiDocKeyValueSerializer()
    form_serializer: BaseFormSerializer = AsciiDocFormSerializer()
    fallback_serializer: BaseFallbackSerializer = AsciiDocFallbackSerializer()

    list_serializer: BaseListSerializer = AsciiDocListSerializer()
    inline_serializer: BaseInlineSerializer = AsciiDocInlineSerializer()

    meta_serializer: BaseMetaSerializer = AsciiDocMetaSerializer()
    annotation_serializer: BaseAnnotationSerializer = AsciiDocAnnotationSerializer()

    params: AsciiDocParams = AsciiDocParams()

    # `**bold **tail` would not close the formatting.
    hoist_decoration_whitespace: ClassVar[bool] = True

    # State of a serialization run, reset when a top-level `serialize()` call starts.
    _depth: int = 0
    _collecting_title: bool = False
    _title: str | None = None
    _section_level: int = 0

    def _claim_title(self, text: str) -> bool:
        """Take the text of a title as the document title, if there is none yet."""
        if not self._collecting_title or self._title is not None:
            return False
        self._title = text
        return True

    def _next_section_level(self, level: int) -> int:
        """Return the level of the next section, at most one below the previous one."""
        self._section_level = min(level, self._section_level + 1, MAX_SECTION_LEVEL)
        return self._section_level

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
        if self._depth == 0:
            self._title = None
            self._section_level = 0
            self._collecting_title = item is None or item is self.doc.body
        self._depth += 1
        try:
            return super().serialize(
                item=item,
                list_level=list_level,
                is_inline_scope=is_inline_scope,
                visited=visited,
                **(dict(delim="\n\n") | kwargs),
            )
        finally:
            self._depth -= 1

    @override
    def serialize_bold(self, text: str, **kwargs: Any) -> str:
        """Apply AsciiDoc-specific bold serialization."""
        return f"**{text}**"

    @override
    def serialize_italic(self, text: str, **kwargs: Any) -> str:
        """Apply AsciiDoc-specific italic serialization."""
        return f"__{text}__"

    @override
    def serialize_underline(self, text: str, **kwargs: Any) -> str:
        """Apply AsciiDoc-specific underline serialization."""
        return f"[.underline]##{text}##"

    @override
    def serialize_strikethrough(self, text: str, **kwargs: Any) -> str:
        """Apply AsciiDoc-specific strikethrough serialization."""
        # marked text does not nest, so underlined text gets both roles on one mark
        if match := re.fullmatch(r"\[\.underline\]##(.*)##", text, flags=re.DOTALL):
            return f"[.underline.line-through]##{match.group(1)}##"
        return f"[.line-through]##{text}##"

    @override
    def serialize_subscript(self, text: str, **kwargs: Any) -> str:
        """Apply AsciiDoc-specific subscript serialization."""
        # the text of a subscript cannot contain spaces
        return "~{}~".format(re.sub(r"\s", "{nbsp}", text))

    @override
    def serialize_superscript(self, text: str, **kwargs: Any) -> str:
        """Apply AsciiDoc-specific superscript serialization."""
        return "^{}^".format(re.sub(r"\s", "{nbsp}", text))

    @override
    def serialize_hyperlink(
        self,
        text: str,
        hyperlink: AnyUrl | PurePath,
        **kwargs: Any,
    ) -> str:
        """Apply AsciiDoc-specific hyperlink serialization, using the ``link:`` macro."""
        # the target of a link macro ends at whitespace or at an opening bracket
        target = re.sub(r"[\x00-\x20\x7f\[\]]", lambda m: f"%{ord(m.group()):02X}", hyperlink_uri(hyperlink))
        if re.search(r"[^\w/:.?=&%@!$,;~-]|_", target) and "++" not in target:
            # a passthrough keeps formatting marks in the target from being applied
            target = f"++{target}++"
        # escape the closing brackets of the text, except those of pass and stem macros
        pieces: list[str] = []
        last = 0
        for match in _PASS_OR_STEM_MACRO_RE.finditer(text):
            pieces.append(text[last : match.start()].replace("]", r"\]"))
            pieces.append(match.group(0))
            last = match.end()
        pieces.append(text[last:].replace("]", r"\]"))
        link_text = "".join(pieces)
        if "=" in _PASS_OR_STEM_MACRO_RE.sub("", link_text):
            # an attribute list with a `=` is parsed as named attributes unless quoted
            link_text = '"{}"'.format(link_text.replace('"', r"\""))
        return f"link:{target}[{link_text}]"

    @override
    def serialize_footnotes(
        self,
        item: FloatingItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's footnotes, one paragraph each."""
        return super().serialize_footnotes(item=item, **{**kwargs, "caption_delim": "\n\n"})

    @override
    def post_process(
        self,
        text: str,
        *,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | PurePath | None = None,
        **kwargs: Any,
    ) -> str:
        """Escape AsciiDoc markup characters, then apply the hyperlink and the formatting.

        The formatting wraps the link, not the reverse: the role of underlined or
        struck-through text (``[.underline]##text##``) is not recognized inside the
        text of a ``link:`` macro.
        """
        params = self.params.merge_with_patch(patch=kwargs)
        res = _escape_inline(text) if params.escape_special_chars else text
        if hyperlink:
            res = super().post_process(text=res, hyperlink=hyperlink, **kwargs)
        return super().post_process(text=res, formatting=formatting, **kwargs)

    def _header_attributes(self, params: AsciiDocParams) -> list[str]:
        """Return the attribute entries of the document header."""
        attrs: list[str] = []
        if any(isinstance(it, FormulaItem) and it.text for it in self.doc.texts):
            attrs.append(":stem: latexmath")
        pictures = self.doc.pictures if params.image_mode != ImageRefMode.PLACEHOLDER else []
        if any(it.captions for it in [*self.doc.tables, *pictures]):
            # docling captions already carry their own label and number
            attrs.extend([":figure-caption!:", ":table-caption!:"])
        return attrs

    @override
    def serialize_doc(
        self,
        *,
        parts: list[SerializationResult],
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a document out of its parts, with the document header first."""
        params = self.params.merge_with_patch(patch=kwargs)
        text_res = _join_blocks(parts)
        if self.requires_page_break():
            page_sep = params.page_break_placeholder or ""
            for full_match, _, _ in self._get_page_breaks(text=text_res):
                text_res = text_res.replace(full_match, page_sep)

        header = ([f"= {self._title}"] if self._title is not None else []) + self._header_attributes(params)
        if header:
            text_res = "\n".join(header) + (f"\n\n{text_res}" if text_res else "")
        return create_ser_result(text=text_res, span_source=parts)

    @override
    def requires_page_break(self) -> bool:
        """Whether to add page breaks."""
        return self.params.page_break_placeholder is not None
