"""Define classes for LaTeX serialization."""

import re
from pathlib import PurePath
from typing import Annotated, Any, ClassVar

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
    _get_annotation_text,
    _should_use_legacy_annotations,
    create_ser_result,
    get_inline_content_group,
    hyperlink_uri,
)
from docling_core.types.doc.base import ImageRefMode
from docling_core.types.doc.document import (
    BaseMeta,
    CodeItem,
    CodeMetaField,
    ContentLayer,
    DescriptionAnnotation,
    DescriptionMetaField,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    EntitiesMetaField,
    FloatingItem,
    Formatting,
    FormItem,
    FormulaItem,
    GroupItem,
    ImageRef,
    InlineGroup,
    KeyValueItem,
    KeywordsMetaField,
    LanguageMetaField,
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
    TableItem,
    TabularChartMetaField,
    TextItem,
    TitleItem,
    TopicsMetaField,
    TrackItem,
)


class LaTeXParams(CommonParams):
    """LaTeX-specific serialization parameters."""

    layers: set[ContentLayer] = {ContentLayer.BODY}

    image_mode: ImageRefMode = ImageRefMode.PLACEHOLDER

    image_placeholder: Annotated[
        str,
        Field(description="LaTeX snippet emitted in place of an image when image_mode is PLACEHOLDER."),
    ] = "% image"

    enable_chart_tables: Annotated[
        bool,
        Field(description="Render tabular-chart data as a LaTeX table after the enclosing figure environment."),
    ] = True

    include_annotations: Annotated[
        bool,
        Field(
            description="Include legacy annotations. Has no effect on meta-based output.",
            deprecated="Setting this to False only suppresses legacy `annotations`; use `blocked_meta_names` to suppress specific meta fields.",
        ),
    ] = True

    indent: Annotated[
        int,
        Field(description="Number of spaces used to indent each level of nested list environments."),
    ] = 2

    page_break_command: Annotated[
        str | None,
        Field(
            description="LaTeX command emitted at every page break. Set to None to omit page breaks.",
            examples=[r"\newpage", r"\clearpage"],
        ),
    ] = None

    escape_latex: Annotated[
        bool,
        Field(description="Escape LaTeX special characters (e.g. `_`, `%`, `&`) in text content."),
    ] = True

    document_class: Annotated[
        str,
        Field(
            description="LaTeX document-class declaration emitted at the top of the preamble.",
            examples=[r"\documentclass[11pt,a4paper]{article}", r"\documentclass{beamer}"],
        ),
    ] = r"\documentclass[11pt,a4paper]{article}"

    packages: Annotated[
        list[str],
        Field(
            description=(
                "LaTeX packages to include in the preamble. "
                "Each entry may be a full `\\usepackage{…}` line or a bare package name."
            ),
        ),
    ] = [
        r"\usepackage[utf8]{inputenc} % allow utf-8 input",
        r"\usepackage[T1]{fontenc}    % use 8-bit T1 fonts",
        r"\usepackage{hyperref}       % hyperlinks",
        r"\usepackage{url}            % simple URL typesetting",
        r"\usepackage{booktabs}       % professional-quality tables",
        r"\usepackage{amsfonts}       % blackboard math symbols",
        r"\usepackage{nicefrac}       % compact symbols for 1/2, etc.",
        r"\usepackage{microtype}      % microtypography",
        r"\usepackage{xcolor}         % colors",
        r"\usepackage{graphicx}       % graphics",
        r"\usepackage[normalem]{ulem} % strikethrough",
    ]


_TITLE_SCAN_RE = re.compile(
    r"\\begin\{verbatim(\*?)\}|%|\\texttt\s*\{|\\title\s*\{|\\.",
    re.DOTALL,
)
_BRACE_TOKEN_RE = re.compile(r"\\.|[{}]", re.DOTALL)


def _find_balanced_group_end(text: str, start: int) -> int | None:
    """Return the index after the closing ``}`` matching the ``{`` before ``start``."""
    depth = 1
    for token in _BRACE_TOKEN_RE.finditer(text, start):
        ch = token.group()
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return token.end()
    return None


def _escape_latex(text: str) -> str:
    """Escape LaTeX special characters in text.

    Note: Do not use inside math or verbatim contexts.
    """
    if not text:
        return text
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "#": r"\#",
        "$": r"\$",
        "%": r"\%",
        "&": r"\&",
        "_": r"\_",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    res = []
    for ch in text:
        res.append(replacements.get(ch, ch))
    return "".join(res)


class LaTeXTextSerializer(BaseModel, BaseTextSerializer):
    """LaTeX-specific text item serializer."""

    @override
    def serialize(
        self,
        *,
        item: TextItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a ``TextItem`` into LaTeX, handling lists, titles, headers, code and formulas.

        Applies post-processing (escape, formatting, hyperlinks) when appropriate and
        returns a ``SerializationResult`` ready to be joined into the document.
        """
        my_visited = visited if visited is not None else set()
        LaTeXParams(**kwargs)
        parts: list[SerializationResult] = []

        # Inline group passthrough
        child_group = get_inline_content_group(item, doc)
        if child_group is not None:
            text = doc_serializer.serialize(item=child_group, is_inline_scope=True, visited=my_visited, **kwargs).text
            post_process = False
        else:
            text = item.text
            post_process = True

        if isinstance(item, ListItem | TitleItem | SectionHeaderItem):
            # For list items, defer environment wrapping to list serializer
            if isinstance(item, ListItem):
                if post_process:
                    text = doc_serializer.post_process(
                        text=text,
                        formatting=item.formatting,
                        hyperlink=item.hyperlink,
                        **kwargs,
                    )
                text_part = f"\\item {text}"
                post_process = False
            elif isinstance(item, TitleItem):
                # Emit document title using \title{...}
                if post_process:
                    text = doc_serializer.post_process(
                        text=text,
                        formatting=item.formatting,
                        hyperlink=item.hyperlink,
                        **kwargs,
                    )
                text_part = f"\\title{{{text}}}"
                post_process = False
            else:
                # Section headers: level 1->section, 2->subsection, 3->subsubsection
                # Raise error for unsupported levels
                if post_process:
                    text = doc_serializer.post_process(
                        text=text,
                        formatting=item.formatting,
                        hyperlink=item.hyperlink,
                        **kwargs,
                    )
                lvl = item.level
                if lvl <= 0 or lvl >= 4:
                    raise ValueError("LaTeX serializer: SectionHeaderItem.level must be in [1, 3]")
                cmd = {1: "section", 2: "subsection", 3: "subsubsection"}[lvl]
                text_part = f"\\{cmd}{{{text}}}"
                post_process = False

        elif isinstance(item, CodeItem):
            # Inline vs block code
            if is_inline_scope:
                # Escape only macro parameter char in inline code to avoid TeX errors
                # Keep other characters (e.g., underscores) as-is to preserve expected output.
                # The escape is a single backslash: `\\` would be a line break and would
                # leave the `#` a macro parameter character, which TeX rejects.
                safe_text = text.replace("#", r"\#")
                text_part = f"\\texttt{{{safe_text}}}"
            else:
                text_part = f"\\begin{{verbatim}}\n{text}\n\\end{{verbatim}}"
            post_process = False

        elif isinstance(item, FormulaItem):
            if text:
                text_part = f"${text}$" if is_inline_scope else f"$${text}$$"
            elif item.orig:
                text_part = "% formula-not-decoded"
            else:
                text_part = ""
            post_process = False

        else:
            # Regular paragraph or inline text
            if post_process:
                text = doc_serializer.post_process(
                    text=text,
                    formatting=item.formatting,
                    hyperlink=item.hyperlink,
                    **kwargs,
                )
            text_part = text

        if text_part:
            parts.append(create_ser_result(text=text_part, span_source=item))

        if isinstance(item, FloatingItem):
            cap_res = doc_serializer.serialize_captions(item=item, **kwargs)
            if cap_res.text:
                parts.append(cap_res)
            footnote_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
            if footnote_res.text:
                parts.append(footnote_res)

        joined = (" " if is_inline_scope else "\n\n").join([p.text for p in parts])

        return create_ser_result(text=joined, span_source=parts)


# Fields serialized first, in the order used by the legacy annotation serializer.
_LEGACY_META_ORDER: tuple[str, ...] = ("classification", "description", "molecule")


def _to_latex_comment(kind: str, text: str) -> str:
    """Render text as a ``% annotation[kind]: …`` LaTeX comment block.

    Every line of a multi-line value is prefixed with ``%``.

    Args:
        kind: The annotation kind label used in the comment tag.
        text: The annotation text to render.

    Returns:
        The formatted comment string, or an empty string if ``text`` is empty
        or contains only whitespace.
    """
    if not text.strip():
        return ""
    first, *rest = text.splitlines()
    return "\n".join([f"% annotation[{kind}]: {first}", *(f"% {ln}" for ln in rest)])


class LaTeXMetaSerializer(BaseModel, BaseMetaSerializer):
    """LaTeX-specific meta serializer."""

    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's meta as LaTeX comments."""
        params = LaTeXParams(**kwargs)
        span_source: DocItem | list[SerializationResult] = item if isinstance(item, DocItem) else []
        if not item.meta:
            return create_ser_result()

        keys = [*item.meta.__class__.model_fields, *item.meta.get_custom_part()]
        keys.sort(key=lambda k: _LEGACY_META_ORDER.index(k) if k in _LEGACY_META_ORDER else len(_LEGACY_META_ORDER))
        comments = [
            tmp
            for key in keys
            if (
                (params.allowed_meta_names is None or key in params.allowed_meta_names)
                and (key not in params.blocked_meta_names)
                and (tmp := self._serialize_meta_field(item.meta, key))
            )
        ]
        return create_ser_result(text="\n".join(comments), span_source=span_source)

    @staticmethod
    def _serialize_meta_field(meta: BaseMeta, name: str) -> str | None:
        if (field_val := getattr(meta, name)) is None:
            return None

        kind = name
        if isinstance(field_val, SummaryMetaField | DescriptionMetaField):
            txt = field_val.text
        elif isinstance(field_val, LanguageMetaField):
            txt = field_val.code.value
        elif isinstance(field_val, EntitiesMetaField):
            txt = ", ".join(f"{m.text} ({m.label})" if m.label is not None else m.text for m in field_val.mentions)
        elif isinstance(field_val, KeywordsMetaField | TopicsMetaField):
            txt = ", ".join(field_val.values)
        elif isinstance(field_val, PictureClassificationMetaField):
            txt = field_val.get_main_prediction().class_name.replace("_", " ")
        elif isinstance(field_val, MoleculeMetaField):
            kind = "molecule_data"  # same kind as the legacy PictureMoleculeData annotation
            txt = field_val.smi
        elif isinstance(field_val, CodeMetaField):
            txt = field_val.text
        elif isinstance(field_val, TabularChartMetaField):
            return None  # rendered as a table by LaTeXPictureSerializer
        else:
            txt = str(field_val or "")

        return _to_latex_comment(kind, txt) or None


class LaTeXAnnotationSerializer(BaseModel, BaseAnnotationSerializer):
    """LaTeX-specific annotation serializer."""

    @override
    def serialize(
        self,
        *,
        item: DocItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize supported annotations of ``item`` as LaTeX comments."""
        res_text: list[str] = []
        for ann in item.get_annotations():
            if isinstance(
                ann,
                PictureClassificationData | DescriptionAnnotation | PictureMoleculeData,
            ):
                if ann_text := _get_annotation_text(ann):
                    if txt := _to_latex_comment(ann.kind, ann_text):
                        res_text.append(txt)
        return create_ser_result(
            text="\n".join(res_text),
            span_source=item,
        )


class LaTeXTableSerializer(BaseTableSerializer):
    """LaTeX-specific table item serializer."""

    @override
    def serialize(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a ``TableItem`` into a LaTeX ``tabular`` wrapped in ``table``."""
        params = LaTeXParams(**kwargs)
        res_parts: list[SerializationResult] = []

        # Build table body
        body_rows: list[list[str]] = []
        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            if item.meta:
                meta_res = doc_serializer.serialize_meta(item=item, **kwargs)
                if meta_res.text:
                    res_parts.append(meta_res)
            elif _should_use_legacy_annotations(params=params, item=item):
                ann_res = doc_serializer.serialize_annotations(item=item, **kwargs)
                if ann_res.text:
                    res_parts.append(ann_res)
            rich_texts: dict[tuple[int, int], str] = {}
            for row in item.data.grid:
                body_row: list[str] = []
                for cell in row:
                    if isinstance(cell, RichTableCell):
                        key = (cell.start_row_offset_idx, cell.start_col_offset_idx)
                        if key not in rich_texts:
                            rich_texts[key] = doc_serializer.serialize(item=cell.ref.resolve(doc=doc), **kwargs).text
                        cell_text = rich_texts[key]
                    else:
                        cell_text = _escape_latex(cell.text) if params.escape_latex else cell.text
                    body_row.append(cell_text.replace("\n", " "))
                body_rows.append(body_row)

        # Convert to LaTeX tabular (without span support for now)
        table_text = ""
        if body_rows:
            ncols = max(len(r) for r in body_rows)
            colspec = "|" + "|".join(["l"] * ncols) + "|"
            lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\hline"]
            # Use a distinct variable name to avoid shadowing the earlier
            # 'row' (which iterates over TableCell lists) and confusing type inference
            for str_row in body_rows:
                line = " & ".join(str_row) + r" \\ \hline"
                lines.append(line)
            lines.append("\\end{tabular}")
            table_text = "\n".join(lines)

        cap_res = doc_serializer.serialize_captions(item=item, **kwargs)
        cap_text = cap_res.text
        footnote_res = doc_serializer.serialize_footnotes(item=item, **kwargs)

        # Keep notes with their table, even when it has no cells or caption.
        if table_text or cap_text or footnote_res.text:
            content = []
            content.append("\\begin{table}[h]")
            if cap_text:
                content.append(f"\\caption{{{cap_text}}}")
            if table_text:
                content.append(table_text)
            if footnote_res.text:
                content.extend(["", footnote_res.text])
            content.append("\\end{table}")
            res_parts.append(
                create_ser_result(
                    text="\n".join(content),
                    span_source=[create_ser_result(span_source=item), cap_res, footnote_res],
                )
            )

        return create_ser_result(
            text="\n\n".join([r.text for r in res_parts if r.text]),
            span_source=res_parts,
        )


class LaTeXPictureSerializer(BasePictureSerializer):
    """LaTeX-specific picture item serializer."""

    @override
    def serialize(
        self,
        *,
        item: PictureItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a ``PictureItem`` into a LaTeX ``figure`` with optional caption and notes."""
        params = LaTeXParams(**kwargs)
        res_parts: list[SerializationResult] = []

        fig_lines: list[str] = []

        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            fig_lines.append("\\begin{figure}[h]")

            # Image inclusion
            img_tex = self._serialize_image_part(
                item=item,
                doc=doc,
                image_mode=params.image_mode,
                image_placeholder=params.image_placeholder,
            ).text
            if img_tex:
                fig_lines.append(img_tex)

            # Caption
            cap_res = doc_serializer.serialize_captions(item=item, **kwargs)
            if cap_res.text:
                fig_lines.append(f"\\caption{{{cap_res.text}}}")

            # Meta and legacy annotations
            if item.meta:
                meta_res = doc_serializer.serialize_meta(item=item, **kwargs)
                if meta_res.text:
                    fig_lines.append(meta_res.text)
            elif _should_use_legacy_annotations(params=params, item=item):
                ann_res = doc_serializer.serialize_annotations(item=item, **kwargs)
                if ann_res.text:
                    fig_lines.append(ann_res.text)

            footnote_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
            if footnote_res.text:
                fig_lines.extend(["", footnote_res.text])

            fig_lines.append("\\end{figure}")
            res_parts.append(
                create_ser_result(
                    text="\n".join(fig_lines),
                    span_source=[create_ser_result(span_source=item), cap_res, footnote_res],
                )
            )

        # Optional chart data as a simple table after the figure
        if params.enable_chart_tables:
            chart_data = None
            if item.meta and item.meta.tabular_chart:
                chart_data = item.meta.tabular_chart.chart_data
            elif _should_use_legacy_annotations(
                params=params,
                item=item,
                kind=PictureTabularChartData.model_fields["kind"].default,
            ):
                # Use __dict__ to avoid re-triggering the deprecated-field warning;
                # _should_use_legacy_annotations already emitted it above.
                tabular_chart_annotations = [
                    ann for ann in item.__dict__.get("annotations", []) if isinstance(ann, PictureTabularChartData)
                ]
                if tabular_chart_annotations:
                    chart_data = tabular_chart_annotations[0].chart_data

            if chart_data is not None:
                temp_doc = DoclingDocument(name="temp")
                temp_table = temp_doc.add_table(data=chart_data)
                latex_table_content = LaTeXDocSerializer(doc=temp_doc).serialize(item=temp_table).text
                if latex_table_content:
                    res_parts.append(
                        create_ser_result(
                            text=latex_table_content,
                            span_source=item,
                        )
                    )

        return create_ser_result(
            text="\n\n".join([r.text for r in res_parts if r.text]),
            span_source=res_parts,
        )

    def _serialize_image_part(
        self,
        *,
        item: PictureItem,
        doc: DoclingDocument,
        image_mode: ImageRefMode,
        image_placeholder: str,
    ) -> SerializationResult:
        if image_mode == ImageRefMode.PLACEHOLDER:
            return create_ser_result(text=image_placeholder, span_source=item)
        elif image_mode == ImageRefMode.REFERENCED:
            if not isinstance(item.image, ImageRef) or (
                isinstance(item.image.uri, AnyUrl) and item.image.uri.scheme == "data"
            ):
                return create_ser_result(text=image_placeholder, span_source=item)
            else:
                return create_ser_result(
                    text=f"\\includegraphics[width=\\linewidth]{{{item.image.uri!s}}}",
                    span_source=item,
                )
        else:  # EMBEDDED not supported natively
            return create_ser_result(
                text="% embedded image not supported in LaTeX serializer",
                span_source=item,
            )


class LaTeXKeyValueSerializer(BaseKeyValueSerializer):
    """LaTeX-specific key-value item serializer."""

    @override
    def serialize(
        self,
        *,
        item: KeyValueItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a ``KeyValueItem``; emits a placeholder when not excluded."""
        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            return create_ser_result(text="% missing-key-value-item", span_source=item)
        else:
            return create_ser_result()


class LaTeXFormSerializer(BaseFormSerializer):
    """LaTeX-specific form item serializer."""

    @override
    def serialize(
        self,
        *,
        item: FormItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a ``FormItem``; emits a placeholder when not excluded."""
        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            return create_ser_result(text="% missing-form-item", span_source=item)
        else:
            return create_ser_result()


class LaTeXListSerializer(BaseModel, BaseListSerializer):
    """LaTeX-specific list serializer."""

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
        """Serialize a list group into a nested ``itemize``/``enumerate`` environment."""
        my_visited = visited if visited is not None else set()
        params = LaTeXParams(**kwargs)
        parts = doc_serializer.get_parts(
            item=item,
            list_level=list_level + 1,
            is_inline_scope=is_inline_scope,
            visited=my_visited,
            **kwargs,
        )
        env = "enumerate" if item.first_item_is_enumerated(doc) else "itemize"
        indent_str = " " * (list_level * params.indent)
        content = "\n".join([p.text for p in parts if p.text])
        text_res = f"{indent_str}\\begin{{{env}}}\n{content}\n{indent_str}\\end{{{env}}}" if content else ""
        return create_ser_result(text=text_res, span_source=parts)


class LaTeXInlineSerializer(BaseInlineSerializer):
    """LaTeX-specific inline group serializer."""

    @override
    def serialize(
        self,
        *,
        item: InlineGroup,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        list_level: int = 0,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize inline children concatenating them faithfully for LaTeX output."""
        parts = doc_serializer.get_parts(
            item=item,
            list_level=list_level,
            is_inline_scope=True,
            **kwargs,
        )
        # Inline runs carry their own significant whitespace; concatenate faithfully.
        text_res = "".join([p.text for p in parts if p.text])
        return create_ser_result(text=text_res, span_source=parts)


class LaTeXFallbackSerializer(BaseFallbackSerializer):
    """LaTeX-specific fallback serializer."""

    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize generic nodes by concatenating serialized children or a placeholder."""
        # a track has no content of its own: it is serialized as its captions and cues
        if isinstance(item, GroupItem | TrackItem):
            parts = doc_serializer.get_parts(item=item, **kwargs)
            if isinstance(item, TrackItem) and (cap_res := doc_serializer.serialize_captions(item=item, **kwargs)).text:
                parts = [cap_res, *parts]
            text_res = "\n\n".join([p.text for p in parts if p.text])
            return create_ser_result(text=text_res, span_source=parts)
        else:
            return create_ser_result(
                text="% missing-text",
                span_source=item if isinstance(item, DocItem) else [],
            )


class LaTeXDocSerializer(DocSerializer):
    """LaTeX-specific document serializer."""

    text_serializer: BaseTextSerializer = LaTeXTextSerializer()
    table_serializer: BaseTableSerializer = LaTeXTableSerializer()
    picture_serializer: BasePictureSerializer = LaTeXPictureSerializer()
    key_value_serializer: BaseKeyValueSerializer = LaTeXKeyValueSerializer()
    form_serializer: BaseFormSerializer = LaTeXFormSerializer()
    fallback_serializer: BaseFallbackSerializer = LaTeXFallbackSerializer()

    list_serializer: BaseListSerializer = LaTeXListSerializer()
    inline_serializer: BaseInlineSerializer = LaTeXInlineSerializer()

    meta_serializer: BaseMetaSerializer = LaTeXMetaSerializer()
    annotation_serializer: BaseAnnotationSerializer = LaTeXAnnotationSerializer()

    params: LaTeXParams = LaTeXParams()

    # `\textbf{bold }tail` renders the same as `\textbf{bold} tail`, but keeping the space
    # outside the group matches the other formats and keeps escaping predictable.
    hoist_decoration_whitespace: ClassVar[bool] = True

    @override
    def _item_wraps_meta(self, item: NodeItem) -> bool:
        """PictureItem and TableItem meta is wrapped inside the figure / table environment."""
        return isinstance(item, (PictureItem, TableItem))

    # `is_inline_scope` never reaches `serialize_meta` via **kwargs (it is a named param).
    # This flag bridges the gap: set by `serialize()` on scope entry, read by `serialize_meta()`
    # to suppress comment blocks mid-sentence.  The guard in `serialize()` prevents re-setting
    # on recursive calls within the same scope.
    _in_inline_scope: bool = False

    @override
    def serialize_meta(self, item: NodeItem, **kwargs: Any) -> SerializationResult:
        """Suppress meta emission when inside an inline scope.

        Items serialized inside an ``InlineGroup`` must not emit meta comment blocks,
        because LaTeX comments break mid-sentence content.
        """
        if self._in_inline_scope and item is not self.doc.body:
            return create_ser_result()
        return super().serialize_meta(item=item, **kwargs)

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
        """Serialize a node, handling the LaTeX-specific body meta placement rule.

        ``doc.body.meta`` must appear inside the ``\\begin{document}``…``\\end{document}``
        environment, so the body branch is handled directly here.

        All other nodes follow the base-class implementation unchanged.
        """
        my_item = item or self.doc.body

        if my_item is not self.doc.body or my_item.meta is None:
            if is_inline_scope and not self._in_inline_scope:
                self._in_inline_scope = True
                try:
                    return super().serialize(
                        item=item,
                        list_level=list_level,
                        is_inline_scope=is_inline_scope,
                        visited=visited,
                        **kwargs,
                    )
                finally:
                    self._in_inline_scope = False
            return super().serialize(
                item=item,
                list_level=list_level,
                is_inline_scope=is_inline_scope,
                visited=visited,
                **kwargs,
            )

        my_kwargs = {**self.params.model_dump(), **kwargs}
        my_visited: set[str] = visited if visited is not None else set()
        my_visited.add(my_item.self_ref)

        body_parts = self.get_parts(visited=my_visited, **my_kwargs)
        meta_res = self.serialize_meta(item=my_item, **my_kwargs)
        if meta_res.text:
            body_parts.append(meta_res)
        return self.serialize_doc(parts=body_parts, **my_kwargs)

    @override
    def serialize_footnotes(self, item: FloatingItem, **kwargs: Any) -> SerializationResult:
        """Keep each note in a local small-text paragraph, including inside floats."""
        params = self.params.merge_with_patch(patch=kwargs)
        results: list[SerializationResult] = []
        if DocItemLabel.FOOTNOTE in params.labels:
            excluded_refs = self.get_excluded_refs(**kwargs)
            for ref in item.footnotes:
                footnote = ref.resolve(self.doc)
                if (
                    not isinstance(footnote, TextItem)
                    or footnote.content_layer not in params.layers
                    or footnote.self_ref in excluded_refs
                ):
                    continue
                text = self.post_process(text=footnote.text, **kwargs)
                if text:
                    results.append(create_ser_result(text=f"{{\\footnotesize {text}\\par}}", span_source=footnote))
        return create_ser_result(text="\n\n".join(r.text for r in results), span_source=results)

    @override
    def serialize_bold(self, text: str, **kwargs: Any) -> str:
        """Return LaTeX for bold text."""
        return f"\\textbf{{{text}}}"

    @override
    def serialize_italic(self, text: str, **kwargs: Any) -> str:
        """Return LaTeX for italic text."""
        return f"\\textit{{{text}}}"

    @override
    def serialize_underline(self, text: str, **kwargs: Any) -> str:
        """Return LaTeX for underlined text."""
        return f"\\underline{{{text}}}"

    @override
    def serialize_strikethrough(self, text: str, **kwargs: Any) -> str:
        """Return LaTeX for strikethrough text (requires ``ulem`` package)."""
        return f"\\sout{{{text}}}"

    @override
    def serialize_subscript(self, text: str, **kwargs: Any) -> str:
        """Return LaTeX for subscript text."""
        return f"$_{{{text}}}$"

    @override
    def serialize_superscript(self, text: str, **kwargs: Any) -> str:
        """Return LaTeX for superscript text."""
        return f"$^{{{text}}}$"

    @override
    def serialize_hyperlink(
        self,
        text: str,
        hyperlink: AnyUrl | PurePath,
        **kwargs: Any,
    ) -> str:
        """Return LaTeX hyperlink command (requires ``hyperref`` package)."""
        # Escape special characters in URL argument to avoid raw `#`, `%`, `_`, etc.
        url_arg = _escape_latex(hyperlink_uri(hyperlink))
        return f"\\href{{{url_arg}}}{{{text}}}"

    @override
    def serialize_doc(
        self,
        *,
        parts: list[SerializationResult],
        **kwargs: Any,
    ) -> SerializationResult:
        r"""Assemble serialized parts into a LaTeX document with environment wrapper.

        Adds optional preamble lines (document class and packages), ensures the
        output starts with "\\begin{document}" and ends with "\\end{document}".
        """
        # Merge any runtime overrides into params
        params = self.params.merge_with_patch(patch=kwargs)

        # Join body content and handle page break replacement within the body
        body_text = "\n\n".join([p.text for p in parts if p.text])
        if params.page_break_command is not None:
            for full_match, _, _ in self._get_page_breaks(text=body_text):
                body_text = body_text.replace(full_match, params.page_break_command)

        # Post-process title: move any \title{...} into the preamble
        # and add \maketitle after \begin{document}
        title_cmd, body_text, needs_maketitle = self._post_process_title(body_text)

        # Build optional preamble
        preamble_lines: list[str] = []
        if params.document_class:
            # Add document class and a blank line after it
            preamble_lines.append(params.document_class)
            preamble_lines.append("")
        for pkg in params.packages:
            line = pkg.strip()
            if not line:
                continue
            if line.startswith("\\"):
                preamble_lines.append(line)
            else:
                preamble_lines.append(f"\\usepackage{{{line}}}")

        # Ensure title (if any) is before \begin{document}
        if title_cmd:
            preamble_lines.append(title_cmd)

        header = "\n".join(preamble_lines + ["", "\\begin{document}"]) if preamble_lines else "\\begin{document}"
        footer = "\\end{document}"

        # Compose final document with optional \maketitle after begin{document}
        body_parts: list[str] = []
        if needs_maketitle:
            body_parts.append("\\maketitle")
        if body_text:
            body_parts.append(body_text)
        body_block = "\n\n".join(body_parts)

        if body_block:
            full_text = f"{header}\n\n{body_block}\n\n{footer}"
        else:
            full_text = f"{header}\n\n{footer}"

        return create_ser_result(text=full_text, span_source=parts)

    @override
    def requires_page_break(self) -> bool:
        """Return True if page break replacement is enabled."""
        return self.params.page_break_command is not None

    def _post_process_title(self, body_text: str) -> tuple[str | None, str, bool]:
        r"""Detect and relocate LaTeX \title{...} commands.

        - Extracts the first \title{...} command found in the body.
        - Removes all \title{...} occurrences from the body.
        - Returns (title_cmd, new_body_text, needs_maketitle).

        Nested groups and escaped braces are preserved in the title content.
        Occurrences inside ``verbatim`` environments, inline ``\texttt{...}``
        spans, and ``%`` comments are left untouched.
        """
        title_cmd: str | None = None
        body_parts: list[str] = []
        cursor = 0
        pos = 0
        text_len = len(body_text)

        while pos < text_len:
            match = _TITLE_SCAN_RE.search(body_text, pos)
            if match is None:
                break
            token = match.group()
            if token == "%":
                nl = body_text.find("\n", match.end())
                pos = nl + 1 if nl != -1 else text_len
            elif token.startswith("\\begin{verbatim"):
                end_tag = f"\\end{{verbatim{match.group(1)}}}"
                end_idx = body_text.find(end_tag, match.end())
                pos = end_idx + len(end_tag) if end_idx != -1 else text_len
            elif token.startswith("\\texttt"):
                end = _find_balanced_group_end(body_text, match.end())
                pos = end if end is not None else match.end()
            elif token.startswith("\\title"):
                end = _find_balanced_group_end(body_text, match.end())
                if end is not None:
                    if title_cmd is None:
                        title_cmd = "\\title{" + body_text[match.end() : end]
                    body_parts.append(body_text[cursor : match.start()])
                    cursor = end
                    pos = end
                else:
                    pos = match.end()
            else:
                pos = match.end()

        if title_cmd is None:
            return None, body_text, False

        body_parts.append(body_text[cursor:])
        # Collapse excess blank lines only where a \title{...} command was removed
        # so intentional blank lines inside verbatim blocks remain intact.
        merged = body_parts[0]
        for part in body_parts[1:]:
            trailing = len(merged) - len(merged.rstrip("\n"))
            leading = len(part) - len(part.lstrip("\n"))
            if trailing + leading > 2:
                drop = trailing + leading - 2
                drop_leading = min(drop, leading)
                part = part[drop_leading:]
                drop_trailing = drop - drop_leading
                if drop_trailing:
                    merged = merged[:-drop_trailing]
            merged += part
        return title_cmd, merged.strip(), True

    def post_process(
        self,
        text: str,
        *,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | PurePath | None = None,
        **kwargs: Any,
    ) -> str:
        """Apply LaTeX escaping before formatting/hyperlinks."""
        params = self.params.merge_with_patch(patch=kwargs)
        res = text
        if params.escape_latex:
            res = _escape_latex(res)
        res = super().post_process(
            text=res,
            formatting=formatting,
            hyperlink=hyperlink,
            **kwargs,
        )
        return res
