"""Define classes for HTML serialization."""

import base64
import html
import logging
import re
from enum import Enum
from functools import cached_property
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path, PurePath
from typing import Any, ClassVar, Optional, Union
from xml.etree.ElementTree import tostring

import latex2mathml.converter
from PIL.Image import Image
from pydantic import AnyUrl, BaseModel, Field, PrivateAttr, computed_field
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
    _should_use_legacy_annotations,
    create_ser_result,
    get_inline_content_group,
    hyperlink_uri,
)
from docling_core.transforms.serializer.html_styles import (
    _get_css_for_single_column,
    _get_css_for_split_page,
)
from docling_core.transforms.visualizer.base import BaseVisualizer
from docling_core.types.doc.base import ImageRefMode
from docling_core.types.doc.document import (
    BaseMeta,
    CodeItem,
    CodeLanguageLabel,
    CodeMetaField,
    ContentLayer,
    DescriptionAnnotation,
    DescriptionMetaField,
    DocItem,
    DoclingDocument,
    EntitiesMetaField,
    FloatingItem,
    FormItem,
    FormulaItem,
    GraphData,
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
from docling_core.types.doc.labels import DocItemLabel, GroupLabel
from docling_core.types.doc.utils import (
    _normalize_image_for_png,
    get_html_tag_with_text_direction,
    get_text_direction,
)

_logger = logging.getLogger(__name__)

_DOUBLE_ESCAPED_CHAR_REF = re.compile(r"&amp;(#x[0-9A-Fa-f]+;)")

# The first start tag of a fragment, up to the end of its name.
_FIRST_START_TAG = re.compile(r"\s*<[A-Za-z][A-Za-z0-9]*(?=[\s/>])")

# A link to the id of an item, as `_anchor_id` derives it. Its content is escaped text, so it holds no other link.
_TARGET_LINK = re.compile(r'<a href="#([a-z_]+-\d+)">(.*?)</a>', re.DOTALL)


def _anchor_id(cref: str) -> str:
    """Derive the HTML id of an item from its reference, e.g. `#/texts/17` gives `texts-17`."""
    return cref.removeprefix("#/").replace("/", "-")


def _add_anchor_id(text: str, anchor: str) -> str:
    """Put `id="<anchor>"` on the first element of an HTML fragment.

    A fragment that starts with text, e.g. a plain inline run, is wrapped in a `<span>`.
    """
    if match := _FIRST_START_TAG.match(text):
        return f'{text[: match.end()]} id="{anchor}"{text[match.end() :]}'
    return f'<span id="{anchor}">{text}</span>'


def _escape_text(text: str, *, keep_newlines: bool) -> str:
    """Escape the text of an item; a line break becomes `<br>` unless newlines are kept."""
    res = html.escape(text, quote=False)
    return res if keep_newlines else res.replace("\n", "<br>")


def _escape_css_string(value: str) -> str:
    """Escape a value so that it stays inside a single-quoted CSS string."""
    return value.replace("\\", "\\\\").replace("'", "\\'").replace("\r", "").replace("\n", "\\A ")


class HTMLOutputStyle(str, Enum):
    """HTML output style."""

    SINGLE_COLUMN = "single_column"
    SPLIT_PAGE = "split_page"


class HTMLParams(CommonParams):
    """HTML-specific serialization parameters."""

    # Default layers to use for HTML export
    layers: set[ContentLayer] = {ContentLayer.BODY}

    # How to handle images
    image_mode: ImageRefMode = ImageRefMode.PLACEHOLDER

    # HTML document properties
    html_lang: str = "en"
    html_head: str | None = None

    css_styles: str | None = None

    add_document_metadata: bool = True
    prettify: bool = True  # Add indentation and line breaks

    # Formula rendering options
    formula_to_mathml: bool = True

    # Allow for different output styles
    output_style: HTMLOutputStyle = HTMLOutputStyle.SINGLE_COLUMN

    # Enable charts to be printed into HTML as tables
    enable_chart_tables: bool = True

    include_annotations: bool = Field(
        default=True,
        description="Include legacy annotations. Has no effect on meta-based output.",
        deprecated="Setting this to False only suppresses legacy `annotations`; use `blocked_meta_names` to suppress specific meta fields.",
    )

    show_original_list_item_marker: bool = True


class HTMLTextSerializer(BaseModel, BaseTextSerializer):
    """HTML-specific text item serializer."""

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
        """Serializes the passed text item to HTML."""
        params = HTMLParams(**kwargs)
        my_visited: set[str] = visited if visited is not None else set()
        res_parts: list[SerializationResult] = []
        post_processed = False

        child_group = get_inline_content_group(item, doc)
        if child_group is not None:
            text = doc_serializer.serialize(item=child_group, visited=my_visited, **kwargs).text
            post_processed = True
        else:
            text = item.text
            if not isinstance(item, FormulaItem):
                is_code = isinstance(item, CodeItem)
                # the link text of each intra-document target becomes a link to the target's id
                link_spans = (
                    doc_serializer.get_target_link_spans(item=item, **kwargs)
                    if isinstance(doc_serializer, HTMLDocSerializer) and not is_code
                    else []
                )
                pieces: list[str] = []
                pos = 0
                for start, end, anchor in link_spans:
                    pieces.append(_escape_text(text[pos:start], keep_newlines=is_code))
                    link_text = _escape_text(text[start:end], keep_newlines=is_code)
                    pieces.append(f'<a href="#{anchor}">{link_text}</a>')
                    pos = end
                pieces.append(_escape_text(text[pos:], keep_newlines=is_code))
                text = "".join(pieces)
            if not isinstance(item, CodeItem | FormulaItem | ListItem):
                text = doc_serializer.post_process(
                    text=text, formatting=item.formatting, hyperlink=item.hyperlink, **kwargs
                )
                post_processed = True

        # Prepare the HTML based on item type
        if isinstance(item, TitleItem | SectionHeaderItem):
            section_level = min(item.level + 1, 6) if isinstance(item, SectionHeaderItem) else 1
            text = get_html_tag_with_text_direction(html_tag=f"h{section_level}", text=text)

        elif isinstance(item, FormulaItem):
            text = self._process_formula(
                item=item,
                text=text,
                orig=item.orig,
                doc=doc,
                image_mode=params.image_mode,
                formula_to_mathml=params.formula_to_mathml,
                is_inline_scope=is_inline_scope,
                text_is_html=child_group is not None,
            )

        elif isinstance(item, CodeItem):
            lang = item.code_language.value.lower() if item.code_language != CodeLanguageLabel.UNKNOWN else ""
            code_class = f' class="language-{html.escape(lang)}"' if lang and not is_inline_scope else ""
            text = f"<code>{text}</code>" if is_inline_scope else f"<pre><code{code_class}>{text}</code></pre>"

        elif isinstance(item, ListItem):
            # List items are handled by list serializer
            text_parts: list[str] = []
            if text:
                if child_group is not None:
                    text = f"\n{text}\n"
                else:
                    text = doc_serializer.post_process(
                        text=text,
                        formatting=item.formatting,
                        hyperlink=item.hyperlink,
                        **kwargs,
                    )
                    post_processed = True
                text_parts.append(text)
            nested_parts = [
                r.text
                for r in doc_serializer.get_parts(
                    item=item,
                    is_inline_scope=is_inline_scope,
                    visited=my_visited,
                    **kwargs,
                )
            ]
            text_parts.extend(nested_parts)
            text = "\n".join(text_parts)
            if nested_parts:
                text = f"\n{text}\n"
            text = (
                get_html_tag_with_text_direction(
                    html_tag="li",
                    text=text,
                    attrs=(
                        {"style": f"list-style-type: '{_escape_css_string(item.marker)} ';"}
                        if params.show_original_list_item_marker and item.marker
                        else {}
                    ),
                )
                if text
                else ""
            )

        elif not is_inline_scope:
            # Regular text item
            text = get_html_tag_with_text_direction(html_tag="p", text=text)

        # Apply formatting and hyperlinks to the parent's own text+tag.
        if not post_processed:
            text = doc_serializer.post_process(
                text=text,
                formatting=item.formatting,
                hyperlink=item.hyperlink,
                **kwargs,
            )

        # Recurse into children for branches that don't already consume them.
        # The leading InlineGroup is already visited; headings can also have
        # body children. ListItem recursion is handled in its branch above.
        if not isinstance(item, ListItem) and item.children and (child_group is None or len(item.children) > 1):
            nested_text = "\n".join(
                r.text
                for r in doc_serializer.get_parts(
                    item=item,
                    is_inline_scope=is_inline_scope,
                    visited=my_visited,
                    **kwargs,
                )
                if r.text
            )
            if nested_text:
                text = f"{text}\n{nested_text}" if text else nested_text

        if text:
            text_res = create_ser_result(text=text, span_source=item)
            res_parts.append(text_res)

        if isinstance(item, FloatingItem):
            cap_res = doc_serializer.serialize_captions(item=item, **kwargs)
            if cap_res.text:
                res_parts.append(cap_res)
            ftn_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
            if ftn_res.text:
                res_parts.append(ftn_res)
            if cap_res.text or ftn_res.text:
                # <figcaption> is only valid inside <figure>, as for pictures
                text = f"<figure>{''.join(r.text for r in res_parts)}</figure>"

        return create_ser_result(text=text, span_source=res_parts)

    def _process_formula(
        self,
        *,
        item: DocItem,
        text: str,
        orig: str,
        doc: DoclingDocument,
        image_mode: ImageRefMode,
        formula_to_mathml: bool,
        is_inline_scope: bool,
        text_is_html: bool = False,
    ) -> str:
        """Process a formula item to HTML/MathML.

        Args:
            item: The formula item.
            text: The formula text, or its serialized HTML if `text_is_html` is set.
            orig: The original formula text, used for the image fallback.
            doc: The document containing the item.
            image_mode: The image mode of the export.
            formula_to_mathml: Whether to convert the formula to MathML.
            is_inline_scope: Whether the formula is rendered inline.
            text_is_html: Whether `text` is already HTML and must not be escaped again.

        Returns:
            The HTML representation of the formula.
        """
        escaped_text = html.escape(text, quote=False)
        plain_text = text if text_is_html else escaped_text

        # If formula is empty, try to use an image fallback
        if (
            text == ""
            and orig != ""
            and len(item.prov) > 0
            and image_mode == ImageRefMode.EMBEDDED
            and (img_fallback := self._get_formula_image_fallback(item=item, orig=orig, doc=doc))
        ):
            return img_fallback

        # Try to generate MathML
        elif formula_to_mathml and text:
            try:
                # Set display mode based on context
                display_mode = "inline" if is_inline_scope else "block"
                mathml_element = latex2mathml.converter.convert_to_element(text, display=display_mode)
                # latex2mathml stores numeric character references as literal element text, which
                # ElementTree escapes again. Revert only those; any other text must stay escaped.
                mathml = _DOUBLE_ESCAPED_CHAR_REF.sub(r"&\1", tostring(mathml_element, encoding="unicode"))
                annotation = f'<annotation encoding="TeX">{escaped_text}</annotation>'
                mathml = mathml.removesuffix("</math>") + annotation + "</math>"

                # Don't wrap in div for inline formulas
                if is_inline_scope:
                    return mathml
                else:
                    return f"<div>{mathml}</div>"

            except Exception:
                img_fallback = self._get_formula_image_fallback(item=item, orig=orig, doc=doc)
                if image_mode == ImageRefMode.EMBEDDED and len(item.prov) > 0 and img_fallback:
                    return img_fallback
                elif text:
                    return f"<pre>{plain_text}</pre>"
                else:
                    return "<pre>Formula not decoded</pre>"

        if formula_to_mathml:
            _logger.warning("Could not parse formula with MathML")

        # Fallback options if we got here
        if text and is_inline_scope:
            return f"<code>{plain_text}</code>"
        elif text and (not is_inline_scope):
            return f"<pre>{plain_text}</pre>"
        elif is_inline_scope:
            return '<span class="formula-not-decoded">Formula not decoded</span>'

        return '<div class="formula-not-decoded">Formula not decoded</div>'

    def _get_formula_image_fallback(self, *, item: DocItem, orig: str, doc: DoclingDocument) -> str | None:
        """Try to get an image fallback for a formula."""
        item_image = item.get_image(doc=doc)
        if item_image is not None:
            img_ref = ImageRef.from_pil(item_image, dpi=72)
            return f'<figure><img src="{img_ref.uri}" alt="{html.escape(orig)}" /></figure>'
        return None


class _SimpleHTMLTableParser(HTMLParser):
    """Simple HTML parser to extract table rows and cells without external dependencies."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self.current_row = None
        self.current_cell = None
        self.current_cell_tag = None
        self.cell_content = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.current_row = {"th_cells": [], "td_cells": [], "html": ""}
        elif tag in ("th", "td") and self.current_row is not None:
            self.current_cell_tag = tag
            self.cell_content = []

    def handle_endtag(self, tag):
        if tag == "tr" and self.current_row is not None:
            self.rows.append(self.current_row)
            self.current_row = None
        elif tag in ("th", "td") and self.current_row is not None:
            cell_text = "".join(self.cell_content).strip()
            if tag == "th":
                self.current_row["th_cells"].append(cell_text)
            else:
                self.current_row["td_cells"].append(cell_text)
            self.current_cell_tag = None
            self.cell_content = []

    def handle_data(self, data):
        if self.current_cell_tag is not None:
            self.cell_content.append(data)


class HTMLTableSerializer(BaseTableSerializer):
    """HTML-specific table item serializer."""

    @override
    def serialize(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed table item to HTML."""
        res_parts: list[SerializationResult] = []
        cap_res = doc_serializer.serialize_captions(item=item, tag="caption", **kwargs)
        if cap_res.text:
            res_parts.append(cap_res)

        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            body = ""
            span_source: DocItem | list[SerializationResult] = []

            for i, row in enumerate(item.data.grid):
                body += "<tr>"
                for j, cell in enumerate(row):
                    rowspan, rowstart = (
                        cell.row_span,
                        cell.start_row_offset_idx,
                    )
                    colspan, colstart = (
                        cell.col_span,
                        cell.start_col_offset_idx,
                    )

                    if rowstart != i:
                        continue
                    if colstart != j:
                        continue

                    if isinstance(cell, RichTableCell):
                        ser_res = doc_serializer.serialize(item=cell.ref.resolve(doc=doc), **kwargs)
                        content = ser_res.text
                        span_source = [ser_res]
                    else:
                        content = html.escape(cell.text.strip()).replace("\n", "<br>")
                        span_source = item

                    celltag = "td"
                    if cell.column_header or cell.row_header or cell.row_section:
                        celltag = "th"

                    opening_tag = f"{celltag}"
                    if rowspan > 1:
                        opening_tag += f' rowspan="{rowspan}"'
                    if colspan > 1:
                        opening_tag += f' colspan="{colspan}"'

                    text_dir = get_text_direction(content)
                    if text_dir == "rtl":
                        opening_tag += f' dir="{text_dir}"'

                    body += f"<{opening_tag}>{content}</{celltag}>"
                body += "</tr>"

            if body:
                body = f"<tbody>{body}</tbody>"
                res_parts.append(create_ser_result(text=body, span_source=span_source))

        text_table = "".join([r.text for r in res_parts])
        text_table = f"<table>{text_table}</table>" if text_table else ""

        ftn_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
        if ftn_res.text:
            res_parts.append(ftn_res)
        text_res = f"{text_table}{ftn_res.text}"

        return create_ser_result(text=text_res, span_source=res_parts)

    @override
    def get_header_and_body_lines(
        self,
        *,
        table_text: str,
        **kwargs: Any,
    ) -> tuple[list[str], list[str]]:
        """Get header lines and body lines from the HTML table.

        Returns:
            A tuple of (header_lines, body_lines) where a row is considered a header row if it contains at least one
                non-empty <th> cell and all <td> cells are empty.
        """
        # Find the position of the first <tr> and last </tr>
        first_tr_pos = table_text.find("<tr")
        last_tr_end_pos = table_text.rfind("</tr>")

        if first_tr_pos == -1 or last_tr_end_pos == -1:
            _logger.warning("No table rows found in the provided content")
            return [], []

        # Adjust last_tr_end_pos to include the closing tag
        last_tr_end_pos += len("</tr>")

        # Split the content
        header_content = table_text[:first_tr_pos].strip()
        rows_content = table_text[first_tr_pos:last_tr_end_pos]
        footer_content = table_text[last_tr_end_pos:].strip()

        headings_list = []
        if header_content:
            headings_list.append(header_content)
        data_list = []

        # Parse rows_content with built-in HTML parser
        try:
            parser = _SimpleHTMLTableParser()
            parser.feed(rows_content)

            for i, row_data in enumerate(parser.rows):
                # Check for non-empty <th> tags (header cells)
                has_nonempty_th = any(row_data["th_cells"])

                # Check for non-empty <td> tags (data cells)
                all_td_empty = all(not cell for cell in row_data["td_cells"])

                # Extract the original row HTML from rows_content
                # Find the i-th <tr> tag
                row_start = rows_content.find("<tr", 0)
                for _ in range(i):
                    row_start = rows_content.find("<tr", row_start + 1)
                    if row_start == -1:
                        break

                if row_start != -1:
                    row_end = rows_content.find("</tr>", row_start)
                    if row_end != -1:
                        row_str = rows_content[row_start : row_end + 5]  # +5 for "</tr>"
                    else:
                        row_str = ""
                else:
                    row_str = ""

                if row_data["th_cells"] and has_nonempty_th and all_td_empty:
                    # This is a heading row
                    if row_str:
                        headings_list.append(row_str)
                else:
                    # Collect remaining rows as data
                    remaining_start = row_start if row_start != -1 else 0
                    remaining_rows = []
                    temp_start = remaining_start
                    while True:
                        tr_pos = rows_content.find("<tr", temp_start)
                        if tr_pos == -1:
                            break
                        tr_end = rows_content.find("</tr>", tr_pos)
                        if tr_end == -1:
                            break
                        remaining_rows.append(rows_content[tr_pos : tr_end + 5])
                        temp_start = tr_end + 5
                    data_list = remaining_rows
                    break  # Stop looking for headers once we hit data rows
        except Exception:
            data_list = [r + "</tr>" for r in rows_content.split("</tr>") if r.strip()]
            _logger.warning("Could not parse html table")

        if footer_content:
            data_list.append(footer_content)

        return headings_list, data_list


def _image_html(item: FloatingItem, doc: DoclingDocument, image_mode: ImageRefMode) -> str:
    """The ``<img>`` of the image of a picture, or of the cover of a track, by the image mode ("" if none)."""
    if image_mode == ImageRefMode.EMBEDDED:
        # short-cut: we already have the image in base64
        if isinstance(item.image, ImageRef) and isinstance(item.image.uri, AnyUrl) and item.image.uri.scheme == "data":
            return f'<img src="{html.escape(str(item.image.uri))}">'
        # get the item.image._pil or crop it out of the page-image
        img = item.get_image(doc)
        if img is not None:
            return f'<img src="data:image/png;base64,{item._image_to_base64(img)}">'
        _logger.warning("Could not get image")
    elif image_mode == ImageRefMode.REFERENCED:
        if isinstance(item.image, ImageRef) and not (
            isinstance(item.image.uri, AnyUrl) and item.image.uri.scheme == "data"
        ):
            return f'<img src="{html.escape(_escape_uri_path(item.image.uri))}">'
    return ""


class HTMLPictureSerializer(BasePictureSerializer):
    """HTML-specific picture item serializer."""

    @override
    def serialize(
        self,
        *,
        item: PictureItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Export picture to HTML format."""

        def get_img_row(imgb64: str, ind: int) -> str:
            row = '<tr><td style="border: 2px solid black; padding: 8px;">'
            row += f'<img src="data:image/png;base64,{imgb64}" alt="image {ind}">'
            row += "</td></tr>\n"
            return row

        params = HTMLParams(**kwargs)

        res_parts: list[SerializationResult] = []

        cap_res = doc_serializer.serialize_captions(
            item=item,
            tag="figcaption",
            **kwargs,
        )
        if cap_res.text:
            res_parts.append(cap_res)

        img_text = ""
        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            if (
                params.image_mode == ImageRefMode.EMBEDDED
                and not (
                    isinstance(item.image, ImageRef)
                    and isinstance(item.image.uri, AnyUrl)
                    and item.image.uri.scheme == "data"
                )
                and len(item.prov) > 1  # more than 1 provenance
            ):
                img_text = '<table style="border-collapse: collapse; width: 100%;">\n'
                for ind, prov in enumerate(item.prov):
                    img = item.get_image(doc, prov_index=ind)

                    if img is not None:
                        imgb64 = item._image_to_base64(img)
                        img_text += get_img_row(imgb64=imgb64, ind=ind)
                    else:
                        _logger.warning("Could not get image")

                img_text += "</table>\n"
            else:
                img_text = _image_html(item=item, doc=doc, image_mode=params.image_mode)

        if img_text:
            res_parts.append(create_ser_result(text=img_text, span_source=item))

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
                html_table_content = temp_table.export_to_html(temp_doc)
                if len(html_table_content) > 0:
                    res_parts.append(create_ser_result(text=html_table_content, span_source=item))

        if item.meta:
            meta_res = doc_serializer.serialize_meta(item=item, **kwargs)
            if meta_res.text:
                res_parts.append(meta_res)

        ftn_res = doc_serializer.serialize_footnotes(item=item, **kwargs)
        if ftn_res.text:
            res_parts.append(ftn_res)

        text_res = "".join([r.text for r in res_parts])
        if text_res:
            text_res = f"<figure>{text_res}</figure>"

        return create_ser_result(text=text_res, span_source=res_parts)


class _HTMLGraphDataSerializer:
    """HTML-specific graph-data item serializer."""

    def serialize(
        self,
        *,
        item: FormItem | KeyValueItem,
        graph_data: GraphData,
        class_name: str,
    ) -> SerializationResult:
        """Serialize the graph-data to HTML."""
        # Build cell lookup by ID
        cell_map = {cell.cell_id: cell for cell in graph_data.cells}

        # Build relationship maps
        child_links: dict[int, list[int]] = {}  # source_id -> list of child_ids (to_child)
        value_links: dict[int, list[int]] = {}  # key_id -> list of value_ids (to_value)
        parents: set[int] = set()  # Set of all IDs that are targets of to_child (to find roots)

        for link in graph_data.links:
            if link.source_cell_id not in cell_map or link.target_cell_id not in cell_map:
                continue

            if link.label.value == "to_child":
                child_links.setdefault(link.source_cell_id, []).append(link.target_cell_id)
                parents.add(link.target_cell_id)
            elif link.label.value == "to_value":
                value_links.setdefault(link.source_cell_id, []).append(link.target_cell_id)

        # Find root cells (cells with no parent)
        root_ids = [cell_id for cell_id in cell_map.keys() if cell_id not in parents]

        # Generate the HTML
        parts = [f'<div class="{class_name}">']

        # If we have roots, make a list structure
        if root_ids:
            parts.append(f'<ul class="{class_name}">')
            rendered: set[int] = set()
            for root_id in root_ids:
                parts.append(
                    self._render_cell_tree(
                        cell_id=root_id,
                        cell_map=cell_map,
                        child_links=child_links,
                        value_links=value_links,
                        level=0,
                        rendered=rendered,
                    )
                )
            parts.append("</ul>")

        # If no hierarchy, fall back to definition list
        else:
            parts.append(f'<dl class="{class_name}">')
            for key_id, value_ids in value_links.items():
                key_cell = cell_map[key_id]
                key_text = html.escape(key_cell.text)
                parts.append(f"<dt>{key_text}</dt>")

                for value_id in value_ids:
                    value_cell = cell_map[value_id]
                    value_text = html.escape(value_cell.text)
                    parts.append(f"<dd>{value_text}</dd>")
            parts.append("</dl>")

        parts.append("</div>")

        return create_ser_result(text="\n".join(parts), span_source=item)

    def _render_cell_tree(
        self,
        cell_id: int,
        cell_map: dict,
        child_links: dict,
        value_links: dict,
        level: int,
        rendered: set[int],
    ) -> str:
        """Recursively render a cell and its children as a nested list.

        Each cell is rendered once per graph: a child that was already rendered is
        skipped. A cell with several parents therefore appears only under the first
        parent that reaches it, and a cycle in the to_child links ends.
        """
        rendered.add(cell_id)
        cell = cell_map[cell_id]
        cell_text = html.escape(cell.text)

        # Format key-value pairs if this cell has values linked
        if cell_id in value_links:
            value_texts = []
            for value_id in value_links[cell_id]:
                if value_id in cell_map:
                    value_cell = cell_map[value_id]
                    value_texts.append(html.escape(value_cell.text))

            cell_text = f"<strong>{cell_text}</strong>: {', '.join(value_texts)}"

        child_ids = [child_id for child_id in child_links.get(cell_id, []) if child_id not in rendered]

        # If this cell has children, create a nested list
        if child_ids:
            children_html = []
            children_html.append(f"<li>{cell_text}</li>")
            children_html.append("<ul>")

            for child_id in child_ids:
                # An earlier sibling's subtree may have rendered this child already.
                if child_id in rendered:
                    continue
                children_html.append(
                    self._render_cell_tree(
                        cell_id=child_id,
                        cell_map=cell_map,
                        child_links=child_links,
                        value_links=value_links,
                        level=level + 1,
                        rendered=rendered,
                    )
                )

            children_html.append("</ul>")
            return "\n".join(children_html)

        elif cell_id in value_links or cell_id in child_links:
            return f"<li>{cell_text}</li>"
        else:
            # Leaf node - just render the cell
            # return f'<li>{cell_text}</li>'
            return ""


class HTMLKeyValueSerializer(BaseKeyValueSerializer):
    """HTML-specific key-value item serializer."""

    @override
    def serialize(
        self,
        *,
        item: KeyValueItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed key-value item to HTML."""
        res_parts: list[SerializationResult] = []

        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            graph_serializer = _HTMLGraphDataSerializer()

            # Add key-value if available
            kv_res = graph_serializer.serialize(
                item=item,
                graph_data=item.graph,
                class_name="key-value-region",
            )
            if kv_res.text:
                res_parts.append(kv_res)

        # Add caption if available
        cap_res = doc_serializer.serialize_captions(item=item, **kwargs)
        if cap_res.text:
            res_parts.append(cap_res)

        text_res = "\n".join([r.text for r in res_parts])

        return create_ser_result(text=text_res, span_source=res_parts)


class HTMLFormSerializer(BaseFormSerializer):
    """HTML-specific form item serializer."""

    @override
    def serialize(
        self,
        *,
        item: FormItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed form item to HTML."""
        res_parts: list[SerializationResult] = []

        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            graph_serializer = _HTMLGraphDataSerializer()

            # Add form if available
            form_res = graph_serializer.serialize(
                item=item,
                graph_data=item.graph,
                class_name="form-container",
            )
            if form_res.text:
                res_parts.append(form_res)

        # Add caption if available
        cap_res = doc_serializer.serialize_captions(item=item, **kwargs)
        if cap_res.text:
            res_parts.append(cap_res)

        text_res = "\n".join([r.text for r in res_parts])

        return create_ser_result(text=text_res, span_source=res_parts)


class HTMLListSerializer(BaseModel, BaseListSerializer):
    """HTML-specific list serializer."""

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
        """Serializes a list to HTML."""
        my_visited: set[str] = visited if visited is not None else set()
        # Get all child parts
        parts = doc_serializer.get_parts(
            item=item,
            list_level=list_level + 1,
            is_inline_scope=is_inline_scope,
            visited=my_visited,
            **kwargs,
        )

        # Add all child parts
        text_res = "\n".join(p.text for p in parts if p.text)
        if text_res:
            tag = "ol" if item.first_item_is_enumerated(doc) else "ul"
            text_res = f"<{tag}>\n{text_res}\n</{tag}>"

        return create_ser_result(text=text_res, span_source=parts)


class HTMLInlineSerializer(BaseInlineSerializer):
    """HTML-specific inline group serializer."""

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
        """Serializes an inline group to HTML."""
        my_visited: set[str] = visited if visited is not None else set()

        # Get all parts with inline scope
        parts = doc_serializer.get_parts(
            item=item,
            list_level=list_level,
            is_inline_scope=True,
            visited=my_visited,
            **kwargs,
        )

        # Inline runs carry their own significant whitespace; concatenate faithfully.
        inline_html = "".join([p.text for p in parts if p.text])

        # Wrap in span if needed
        if inline_html:
            inline_html = f"<span class='inline-group'>{inline_html}</span>"

        return create_ser_result(text=inline_html, span_source=parts)


class HTMLFallbackSerializer(BaseFallbackSerializer):
    """HTML-specific fallback serializer."""

    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Fallback serializer for items not handled by other serializers."""
        # a track is serialized as its captions, its cover (like the image of a picture) and its cues
        if isinstance(item, GroupItem | TrackItem):
            parts = doc_serializer.get_parts(item=item, **kwargs)
            text_res = "\n".join([p.text for p in parts if p.text])
            if isinstance(item, GroupItem) and item.label == GroupLabel.ASIDE and text_res:
                # content outside the main flow: a sidebar, a side note, a pull quote
                text_res = f"<aside>\n{text_res}\n</aside>"
            if isinstance(item, TrackItem):
                head: list[SerializationResult] = []
                if (cap_res := doc_serializer.serialize_captions(item=item, **kwargs)).text:
                    head.append(cap_res)
                if item.image is not None and item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
                    params = HTMLParams(**kwargs)
                    if cover := _image_html(item=item, doc=doc, image_mode=params.image_mode):
                        head.append(create_ser_result(text=cover, span_source=item))
                if head:
                    # a <figcaption> needs a <figure>, which also holds the cover
                    parts = [*head, *parts]
                    head_text = "\n".join(r.text for r in head)
                    text_res = f"<figure>\n{head_text}\n{text_res}\n</figure>"
            return create_ser_result(text=text_res, span_source=parts)
        else:
            return create_ser_result(
                text=f"<!-- Unhandled item type: {item.__class__.__name__} -->",
                span_source=item if isinstance(item, DocItem) else [],
            )


class HTMLMetaSerializer(BaseModel, BaseMetaSerializer):
    """HTML-specific meta serializer."""

    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's meta."""
        params = HTMLParams(**kwargs)
        field_parts = (
            [
                tmp
                for key in (list(item.meta.__class__.model_fields) + list(item.meta.get_custom_part()))
                if (
                    (params.allowed_meta_names is None or key in params.allowed_meta_names)
                    and (key not in params.blocked_meta_names)
                    and (tmp := self._serialize_meta_field(item.meta, key))
                )
            ]
            if item.meta is not None and item.meta.has_content()
            else []
        )
        if not field_parts:
            text = ""
        else:
            inner = "".join(field_parts)
            text = f'<details class="docling-meta"><summary>Meta</summary>{inner}</details>'
        return create_ser_result(
            text=text,
            span_source=item if isinstance(item, DocItem) else [],
            # NOTE for now using an empty span source for GroupItems
        )

    def _serialize_meta_field(self, meta: BaseMeta, name: str) -> str | None:
        if (field_val := getattr(meta, name)) is not None:
            is_html_markup = False

            if isinstance(field_val, SummaryMetaField):
                txt = field_val.text
            elif isinstance(field_val, LanguageMetaField):
                txt = field_val.code.value
            elif isinstance(field_val, EntitiesMetaField):
                txt = ", ".join(
                    (
                        f"{mention.text} ({mention.label}, [{mention.charspan[0]},{mention.charspan[1]}])"
                        if mention.label is not None and mention.charspan
                        else f"{mention.text} ({mention.label})"
                        if mention.label is not None
                        else f"{mention.text} ([{mention.charspan[0]},{mention.charspan[1]}])"
                        if mention.charspan
                        else mention.text
                    )
                    for mention in field_val.mentions
                )
            elif isinstance(field_val, KeywordsMetaField | TopicsMetaField):
                txt = ", ".join(field_val.values)
            elif isinstance(field_val, DescriptionMetaField):
                txt = field_val.text
            elif isinstance(field_val, PictureClassificationMetaField):
                txt = self._humanize_text(field_val.get_main_prediction().class_name)
            elif isinstance(field_val, MoleculeMetaField):
                txt = field_val.smi
            elif isinstance(field_val, TabularChartMetaField):
                temp_doc = DoclingDocument(name="temp")
                temp_table = temp_doc.add_table(data=field_val.chart_data)
                table_content = temp_table.export_to_html(temp_doc).strip()
                if table_content:
                    txt = table_content
                    is_html_markup = True
                else:
                    return None
            elif isinstance(field_val, CodeMetaField):
                lang = field_val.language.value.lower() if field_val.language else ""
                escaped_lang = html.escape(lang)
                escaped_code = html.escape(field_val.text)
                code_class = f' class="language-{escaped_lang}"' if lang else ""
                txt = f'<pre class="docling-meta-code"><code{code_class}>{escaped_code}</code></pre>'
                is_html_markup = True
            elif tmp := str(field_val or ""):
                txt = tmp
            else:
                return None

            # Escape plain text content for safe HTML output.
            # HTML markup fields (TabularChartMetaField, CodeMetaField) are already properly formatted.
            if not is_html_markup:
                txt = html.escape(txt, quote=False)

            escaped_name = html.escape(name, quote=True)
            return (
                f'<div class="docling-meta-field" data-meta-name="{escaped_name}">'
                f'<span class="docling-meta-field-label">{escaped_name}:</span> '
                f'<span class="docling-meta-field-value">{txt}</span>'
                f"</div>"
            )
        else:
            return None


class HTMLAnnotationSerializer(BaseModel, BaseAnnotationSerializer):
    """HTML-specific annotation serializer."""

    @override
    def serialize(
        self,
        *,
        item: DocItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed annotation to HTML format."""
        res_parts: list[SerializationResult] = []
        for ann in item.get_annotations():
            if isinstance(
                ann,
                PictureClassificationData | DescriptionAnnotation | PictureMoleculeData,
            ):
                if ann_text := _get_annotation_text(ann):
                    text_dir = get_text_direction(ann_text)
                    dir_str = f' dir="{text_dir}"' if text_dir == "rtl" else ""
                    ann_ser_res = create_ser_result(
                        text=(f'<div data-annotation-kind="{ann.kind}"{dir_str}>{html.escape(ann_text)}</div>'),
                        span_source=item,
                    )
                    res_parts.append(ann_ser_res)

        return create_ser_result(
            text=" ".join([r.text for r in res_parts if r.text]),
            span_source=res_parts,
        )


class HTMLDocSerializer(DocSerializer):
    """HTML-specific document serializer."""

    text_serializer: BaseTextSerializer = HTMLTextSerializer()
    table_serializer: BaseTableSerializer = HTMLTableSerializer()
    picture_serializer: BasePictureSerializer = HTMLPictureSerializer()
    key_value_serializer: BaseKeyValueSerializer = HTMLKeyValueSerializer()
    form_serializer: BaseFormSerializer = HTMLFormSerializer()
    fallback_serializer: BaseFallbackSerializer = HTMLFallbackSerializer()

    list_serializer: BaseListSerializer = HTMLListSerializer()
    inline_serializer: BaseInlineSerializer = HTMLInlineSerializer()

    meta_serializer: BaseMetaSerializer = HTMLMetaSerializer()
    annotation_serializer: BaseAnnotationSerializer = HTMLAnnotationSerializer()

    params: HTMLParams = HTMLParams()

    hoist_decoration_whitespace: ClassVar[bool] = True

    # ids written for target items in the current serialization of the body
    _emitted_anchors: set[str] = PrivateAttr(default_factory=set)

    @computed_field  # type: ignore[misc]
    @cached_property
    def _targets_of_some_item(self) -> set[str]:
        """References of the items that some text item points at with its `targets`."""
        refs: set[str] = set()
        for text_item in self.doc.texts:
            for target in text_item.targets:
                try:
                    target.resolve(doc=self.doc)
                except (IndexError, AttributeError):
                    continue  # a target that does not exist gets no link
                refs.add(target.cref)
        return refs

    def get_target_link_spans(self, *, item: TextItem, **kwargs: Any) -> list[tuple[int, int, str]]:
        """Get the spans of the item's text that link to a target in this document.

        An entry of `targets` without a range takes the whole text, without the whitespace at its edges.
        An item with a `hyperlink` gets no span, as a link cannot be inside another link.

        Args:
            item: The text item whose targets are looked up.
            **kwargs: The serialization parameters of the current call.

        Returns:
            Non-overlapping `(start, end, anchor)` tuples in text order; `anchor` is the id of the target.
        """
        if not item.targets or item.hyperlink is not None:
            return []
        if not self.params.merge_with_patch(patch=kwargs).include_hyperlinks:
            return []
        text = item.text
        spans: list[tuple[int, int, str]] = []
        for target in item.targets:
            if target.cref not in self._targets_of_some_item:
                continue
            start, end = target.range or (len(text) - len(text.lstrip()), len(text.rstrip()))
            if 0 <= start < end <= len(text):
                spans.append((start, end, _anchor_id(target.cref)))
        spans.sort()
        res: list[tuple[int, int, str]] = []
        for span in spans:
            if not res or span[0] >= res[-1][1]:  # of two spans that overlap, the first one stays
                res.append(span)
        return res

    @override
    def serialize(self, *, item: NodeItem | None = None, **kwargs: Any) -> SerializationResult:
        """Serialize a given node; an item that is a target of some text item gets an id."""
        res = super().serialize(item=item, **kwargs)
        if item is not None and res.text and item.self_ref in self._targets_of_some_item:
            anchor = _anchor_id(item.self_ref)
            self._emitted_anchors.add(anchor)
            res = res.model_copy(update={"text": _add_anchor_id(res.text, anchor)})
        return res

    @override
    def _serialize_body(self, **kwargs: Any) -> SerializationResult:
        """Serialize the document body; a link to a target that got no id becomes plain text again."""
        self._emitted_anchors = set()
        res = super()._serialize_body(**kwargs)
        # a target can be left out (another page, another layer, no output): its links would dangle
        missing_anchors = {_anchor_id(cref) for cref in self._targets_of_some_item} - self._emitted_anchors
        if missing_anchors:
            text = _TARGET_LINK.sub(
                lambda match: match.group(2) if match.group(1) in missing_anchors else match.group(0),
                res.text,
            )
            res = res.model_copy(update={"text": text})
        return res

    @override
    def _item_wraps_meta(self, item: NodeItem) -> bool:
        """PictureItem meta is wrapped inside the figure element."""
        return isinstance(item, PictureItem)

    @override
    def serialize_bold(self, text: str, **kwargs: Any) -> str:
        """Apply HTML-specific bold serialization."""
        return f"<strong>{text}</strong>"

    @override
    def serialize_italic(self, text: str, **kwargs: Any) -> str:
        """Apply HTML-specific italic serialization."""
        return f"<em>{text}</em>"

    @override
    def serialize_underline(self, text: str, **kwargs: Any) -> str:
        """Apply HTML-specific underline serialization."""
        return f"<u>{text}</u>"

    @override
    def serialize_strikethrough(self, text: str, **kwargs: Any) -> str:
        """Apply HTML-specific strikethrough serialization."""
        return f"<del>{text}</del>"

    @override
    def serialize_subscript(self, text: str, **kwargs: Any) -> str:
        """Apply HTML-specific subscript serialization."""
        return f"<sub>{text}</sub>"

    @override
    def serialize_superscript(self, text: str, **kwargs: Any) -> str:
        """Apply HTML-specific superscript serialization."""
        return f"<sup>{text}</sup>"

    @override
    def serialize_quote(self, text: str, **kwargs: Any) -> str:
        """Apply HTML-specific inline quote serialization."""
        return f"<q>{text}</q>"

    @override
    def serialize_hyperlink(
        self,
        text: str,
        hyperlink: AnyUrl | PurePath,
        **kwargs: Any,
    ) -> str:
        """Apply HTML-specific hyperlink serialization."""
        return f'<a href="{html.escape(hyperlink_uri(hyperlink))}">{text}</a>'

    @override
    def serialize_doc(
        self,
        parts: list[SerializationResult],
        visualizer: BaseVisualizer | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a document out of its pages."""

        def _serialize_page_img(page_img: Image):
            buffered = BytesIO()
            _normalize_image_for_png(page_img).save(buffered, format="PNG")
            img_bytes = buffered.getvalue()  # Get the byte data

            # Encode to Base64 and decode to string
            img_base64 = base64.b64encode(img_bytes).decode("utf-8")
            img_text = f'<img src="data:image/png;base64,{img_base64}">'

            return f"<figure>{img_text}</figure>"

        # Create HTML structure
        html_parts = [
            "<!DOCTYPE html>",
            "<html>",
            self._generate_head(),
            "<body>",
        ]

        if self.params.output_style == HTMLOutputStyle.SPLIT_PAGE:
            applicable_pages = self._get_applicable_pages()

            html_content = "\n".join([p.text for p in parts if p.text])
            next_page: int | None = None
            prev_full_match_end = 0
            pages = {}
            for full_match, prev_page, next_page in self._get_page_breaks(html_content):
                this_match_start = html_content.find(full_match)
                pages[prev_page] = html_content[prev_full_match_end:this_match_start]
                prev_full_match_end = this_match_start + len(full_match)

            # capture last page
            if next_page is not None:
                pages[next_page] = html_content[prev_full_match_end:]
            elif applicable_pages is not None and len(applicable_pages) == 1:
                pages[applicable_pages[0]] = html_content

            html_parts.append("<table>")
            html_parts.append("<tbody>")

            vized_pages_dict: dict[int | None, Image] = {}
            if visualizer:
                vized_pages_dict = visualizer.get_visualization(doc=self.doc)

            for page_no, page in pages.items():
                if isinstance(page_no, int):
                    if applicable_pages is not None and page_no not in applicable_pages:
                        continue
                    page_img = self.doc.pages[page_no].image
                    vized_page = vized_pages_dict.get(page_no)

                    html_parts.append("<tr>")

                    html_parts.append("<td>")

                    if vized_page:
                        html_parts.append(_serialize_page_img(page_img=vized_page))
                    # short-cut: we already have the image in base64
                    elif (
                        (page_img is not None)
                        and isinstance(page_img, ImageRef)
                        and isinstance(page_img.uri, AnyUrl)
                        and page_img.uri.scheme == "data"
                    ):
                        img_text = f'<img src="{html.escape(str(page_img.uri))}">'
                        html_parts.append(f"<figure>{img_text}</figure>")

                    elif (page_img is not None) and (page_img._pil is not None):
                        html_parts.append(_serialize_page_img(page_img=page_img._pil))
                    else:
                        html_parts.append("<figure>no page-image found</figure>")

                    html_parts.append("</td>")

                    html_parts.append("<td>")
                    html_parts.append(f"<div class='page'>\n{page}\n</div>")
                    html_parts.append("</td>")

                    html_parts.append("</tr>")
                else:
                    raise ValueError("We need page-indices to leverage `split_page_view`")

            html_parts.append("</tbody>")
            html_parts.append("</table>")

        elif self.params.output_style == HTMLOutputStyle.SINGLE_COLUMN:
            # Add all pages
            html_content = "\n".join([p.text for p in parts if p.text])
            html_content = f"<div class='page'>\n{html_content}\n</div>"
            html_parts.append(html_content)
        else:
            raise ValueError(f"unknown output-style: {self.params.output_style}")

        # Close HTML structure
        html_parts.extend(["</body>", "</html>"])

        # Join with newlines
        html_content = "\n".join(html_parts)

        return create_ser_result(text=html_content, span_source=parts)

    def _anchor_attr(self, item: NodeItem) -> str:
        """Get the id attribute of an item that is a target of some text item, else an empty string."""
        if item.self_ref not in self._targets_of_some_item:
            return ""
        anchor = _anchor_id(item.self_ref)
        self._emitted_anchors.add(anchor)
        return f' id="{anchor}"'

    @override
    def serialize_captions(
        self,
        item: FloatingItem,
        tag: str = "figcaption",
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's captions."""
        params = self.params.merge_with_patch(patch=kwargs)
        results: list[SerializationResult] = []
        text_res = ""
        excluded_refs = self.get_excluded_refs(**kwargs)

        if DocItemLabel.CAPTION in params.labels:
            for cap in item.captions:
                if (
                    isinstance(it := cap.resolve(self.doc), TextItem)
                    and it.content_layer in params.layers
                    and it.self_ref not in excluded_refs
                ):
                    parts = [html.escape(it.text)]
                    parts.extend(p.text for p in self.get_parts(item=it, is_inline_scope=True, **kwargs))
                    text_cap = " ".join(p for p in parts if p)
                    text_dir = get_text_direction(it._get_plain_text(self.doc))
                    dir_str = f' dir="{text_dir}"' if text_dir == "rtl" else ""
                    dir_str += self._anchor_attr(it)
                    cap_ser_res = create_ser_result(
                        text=(f'<div class="caption"{dir_str}>{text_cap}</div>'),
                        span_source=it,
                    )
                    results.append(cap_ser_res)

        if (
            item.self_ref not in excluded_refs
            and isinstance(item, PictureItem | TableItem)
            and _should_use_legacy_annotations(params=params, item=item)
        ):
            ann_res = self.serialize_annotations(
                item=item,
                **kwargs,
            )
            if ann_res.text:
                results.append(ann_res)

        text_res = params.caption_delim.join([r.text for r in results])
        if text_res:
            text_res = f"<{tag}>{text_res}</{tag}>"
        return create_ser_result(text=text_res, span_source=results)

    @override
    def serialize_footnotes(
        self,
        item: FloatingItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's footnotes."""
        params = self.params.merge_with_patch(patch=kwargs)
        results: list[SerializationResult] = []
        excluded_refs = self.get_excluded_refs(**kwargs)

        if DocItemLabel.FOOTNOTE in params.labels:
            for ftn in item.footnotes:
                if isinstance(it := ftn.resolve(self.doc), TextItem) and it.self_ref not in excluded_refs:
                    text_ftn = it.text
                    text_dir = get_text_direction(text_ftn)
                    dir_str = f' dir="{text_dir}"' if text_dir == "rtl" else ""
                    dir_str += self._anchor_attr(it)
                    results.append(
                        create_ser_result(
                            text=(f'<div class="footnote"{dir_str}>{html.escape(text_ftn)}</div>'),
                            span_source=it,
                        )
                    )

        text_res = "".join([r.text for r in results])
        return create_ser_result(text=text_res, span_source=results)

    def _generate_head(self) -> str:
        """Generate the HTML head section with metadata and styles."""
        params = self.params

        if self.params.html_head is not None:
            return self.params.html_head

        head_parts = ["<head>", '<meta charset="UTF-8"/>']

        # Add metadata if requested
        if params.add_document_metadata:
            if self.doc.name:
                head_parts.append(f"<title>{html.escape(self.doc.name)}</title>")
            else:
                head_parts.append("<title>Docling Document</title>")

            head_parts.append('<meta name="generator" content="Docling HTML Serializer"/>')

        # Add default styles or custom CSS
        if params.css_styles:
            if params.css_styles.startswith("<style>") and params.css_styles.endswith("</style>"):
                head_parts.append(f"\n{params.css_styles}\n")
            else:
                head_parts.append(f"<style>\n{params.css_styles}\n</style>")
        elif self.params.output_style == HTMLOutputStyle.SPLIT_PAGE:
            head_parts.append(_get_css_for_split_page())
        elif self.params.output_style == HTMLOutputStyle.SINGLE_COLUMN:
            head_parts.append(_get_css_for_single_column())
        else:
            raise ValueError(f"unknown output-style: {self.params.output_style}")

        head_parts.append("</head>")

        if params.prettify:
            return "\n".join(head_parts)
        else:
            return "".join(head_parts)

    def _get_default_css(self) -> str:
        """Return default CSS styles for the HTML document."""
        return "<style></style>"

    @override
    def requires_page_break(self):
        """Whether to add page breaks."""
        return self.params.output_style == HTMLOutputStyle.SPLIT_PAGE
