"""Define classes for DocLang serialization.

Aligned to the DocLang specification version ``_DOCLANG_VERSION``. A ``<track>`` is
written without ``<chapter>`` and per-cue ``<audio>``, which have no counterpart in
``DoclingDocument`` yet.
"""

import base64
import copy
import re
import warnings
import xml.etree.ElementTree as ET
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
from io import BytesIO
from pathlib import Path, PurePath
from typing import Annotated, Any, Optional, Union, cast
from xml.dom.minidom import Element, Node, Text

from defusedxml.ElementTree import fromstring
from defusedxml.minidom import parseString
from pydantic import BaseModel, Field, PrivateAttr
from pydantic.networks import AnyUrl
from typing_extensions import override

from docling_core.transforms.serializer._doclang_utils import (
    _COLLAPSIBLE_WHITESPACE_RE,
    _DOCLANG_LABEL_UNDEFINED,
    _DOCLANG_META_TAG_SMILES,
    _DOCLANG_VERSION,
    _ELEMENT_HEAD_TAGS,
    _RAW_TEXT_TAGS,
    DOCLANG_DFLT_RESOLUTION,
    DOCLANG_NAMESPACE,
    DocLangAttributeKey,
    DocLangAttributeValue,
    DocLangToken,
    DocLangVocabulary,
    _append_textual_fragment,
    _code_language_label_from_doclang,
    _code_language_label_to_doclang,
    _create_location_tokens_for_bbox,
    _create_location_tokens_for_item,
    _escape_xml_attr,
    _is_virtual_text,
    _is_virtual_text_part,
    _merge_table_data,
    _picture_classification_label_from_doclang,
    _picture_classification_label_to_doclang,
    _provenance_with_charspan,
    _thread_table_merge_offset,
    _unwrap_redundant_content,
    _wrap,
    _wrap_field_kv_markup_if_needed,
    _wrap_in_field_item_if_needed,
    _wrap_in_field_region_if_needed,
    _wrap_token,
    _xml_error_context,
)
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
    _PageBreakNode,
    _PageBreakSerResult,
    create_ser_result,
    hyperlink_uri,
)
from docling_core.types.doc import (
    BaseMeta,
    BoundingBox,
    CodeItem,
    ContentLayer,
    DocItem,
    DoclingDocument,
    FloatingItem,
    Formatting,
    FormItem,
    InlineGroup,
    KeyValueItem,
    ListGroup,
    ListItem,
    MetaFieldName,
    MoleculeMetaField,
    NodeItem,
    PictureClassificationMetaField,
    PictureClassificationPrediction,
    PictureItem,
    PictureMeta,
    ProvenanceItem,
    RefItem,
    Script,
    SectionHeaderItem,
    Size,
    TableCell,
    TableData,
    TableItem,
    TabularChartMetaField,
    TextItem,
    TrackItem,
    TrackSource,
)
from docling_core.types.doc.base import CoordOrigin, ImageRefMode
from docling_core.types.doc.document import (
    FieldHeadingItem,
    FieldItem,
    FieldRegionItem,
    FieldValueItem,
    FormulaItem,
    GroupItem,
    RichTableCell,
    TitleItem,
)
from docling_core.types.doc.labels import (
    CodeLanguageLabel,
    DocItemLabel,
    GroupLabel,
    PictureClassificationLabel,
)
from docling_core.types.doc.utils import _normalize_image_for_png, get_text_direction

__all__ = [
    "ContentType",
    "DocLangDocSerializer",
    "DocLangParams",
    "DocLangVocabulary",
    "EscapeMode",
    "LabelMode",
    "LayerMode",
    "WrapMode",
]


def _create_page_break_markup(node: _PageBreakNode) -> str:
    """Return the internal page-break placeholder replaced in ``serialize_doc``."""
    return f"#_#_DOCLING_DOC_PAGE_BREAK_{node.prev_page}_{node.next_page}_#_#"


def _suppress_document_page_break(
    doc_serializer: BaseDocSerializer,
    *,
    prev_page: int,
    next_page: int,
) -> None:
    """Skip a duplicate document-level page break already emitted by list/table threading."""
    if isinstance(doc_serializer, DocLangDocSerializer):
        doc_serializer._suppressed_page_breaks.add((prev_page, next_page))


def _allocate_thread_id(doc_serializer: BaseDocSerializer, node: NodeItem) -> str:
    """Allocate a document-scoped positive ``thread_id`` in reading order."""
    if isinstance(doc_serializer, DocLangDocSerializer):
        return doc_serializer.allocate_thread_id(node)
    raise TypeError("DocLang threading requires DocLangDocSerializer")


def _join_with_page_breaks(
    doc_serializer: BaseDocSerializer,
    segments: list[tuple[str, int | None]],
    *,
    next_page: int | None,
    delim: str,
) -> str:
    """Join segments, adding a page break wherever the page changes, up to ``next_page``."""
    out: list[str] = []
    prev_page: int | None = None
    for text, page_no in [*segments, ("", next_page)]:
        if prev_page is not None and page_no is not None and page_no != prev_page:
            _suppress_document_page_break(doc_serializer, prev_page=prev_page, next_page=page_no)
            pb = _PageBreakNode(self_ref=f"#/pb/{len(out)}", prev_page=prev_page, next_page=page_no)
            out.append(_create_page_break_markup(pb))
        if text:
            out.append(f"{text}{delim}")
        if page_no is not None:
            prev_page = page_no
    return "".join(out)


def _primary_page_no(node: NodeItem) -> int | None:
    """Return the primary page number for a document item, if known."""
    if isinstance(node, DocItem) and node.prov:
        return node.prov[0].page_no
    return None


class EscapeMode(str, Enum):
    """XML escape mode for DocLang output."""

    ALWAYS = "always"  # wrap all text in CDATA
    AUTO = "auto"  # wrap text in CDATA only if it contains special characters


class WrapMode(str, Enum):
    """Explicit content-wrapper mode for DocLang output."""

    ALWAYS = "always"  # wrap all text in an explicit wrapper element
    AUTO = "auto"  # wrap text with leading/trailing whitespace or newlines


class LayerMode(str, Enum):
    """Content-layer element emission mode for DocLang output."""

    ALWAYS = "always"  # always include the layer element
    AUTO = "auto"  # include layer only when it differs from the default


class LabelMode(str, Enum):
    """Element-head label emission mode for DocLang output."""

    ALWAYS = "always"  # always emit label, using ``undefined`` when absent
    AUTO = "auto"  # emit label only when present and not ``undefined``


class ContentType(str, Enum):
    """Content type for DocLang output."""

    REF_CAPTION = "ref_caption"
    REF_FOOTNOTE = "ref_footnote"

    TEXT_CODE = "text_code"
    TEXT_FORMULA = "text_formula"
    TEXT_OTHER = "text_other"
    TABLE = "table"
    CHART = "chart"
    TABLE_CELL = "table_cell"
    PICTURE = "picture"
    CHEMISTRY = "chemistry"


_DEFAULT_CONTENT_TYPES: set[ContentType] = set(ContentType)


def _advanced_field(*, detail: str = "") -> Any:
    """Build a Pydantic ``Field`` for advanced ``DocLangParams`` members."""
    description = "Advanced parameter, meant for internal use."
    if detail:
        description = f"{description} {detail}"
    return Field(description=description)


class DocLangParams(CommonParams):
    """DocLang-specific serialization parameters independent of DocLang."""

    # Override parent's layers to default to all ContentLayers
    layers: set[ContentLayer] = set(ContentLayer)

    # Advanced parameters (meant for internal use):

    # Geometry & content controls (aligned with DocLang defaults)
    xsize: Annotated[int, _advanced_field()] = DOCLANG_DFLT_RESOLUTION
    ysize: Annotated[int, _advanced_field()] = DOCLANG_DFLT_RESOLUTION
    add_location: Annotated[bool, _advanced_field()] = True
    add_table_cell_location: Annotated[bool, _advanced_field()] = False
    add_referenced_caption: Annotated[bool, _advanced_field()] = True
    add_referenced_footnote: Annotated[bool, _advanced_field()] = True
    add_page_break: Annotated[
        bool,
        _advanced_field(
            detail=(
                "Emit <page_break/> between content on different pages. When False, a list that "
                "spans pages is serialized as one <list>, and the fragments of a multi-page "
                "text item or table stay threaded without a page break between them."
            ),
        ),
    ] = True
    add_content: Annotated[bool, _advanced_field()] = True
    content_types: Annotated[
        set[ContentType],
        _advanced_field(detail="Types of content to serialize (only relevant if add_content is True)."),
    ] = _DEFAULT_CONTENT_TYPES
    layer_mode: Annotated[
        LayerMode,
        _advanced_field(
            detail="Docling-only layers use the closest layer supported by DocLang.",
        ),
    ] = LayerMode.AUTO
    # DocLang formatting
    pretty_indentation: Annotated[
        str | None,
        _advanced_field(detail='None means minimized serialization, "" means no indentation.'),
    ] = 2 * " "
    preserve_empty_non_selfclosing: Annotated[bool, _advanced_field()] = True
    suppress_empty_elements: Annotated[
        bool,
        _advanced_field(
            detail=(
                "When True, text items that produce no content (no text, no location) are "
                "completely omitted rather than emitting an empty open/close tag pair."
            ),
        ),
    ] = False
    escape_mode: Annotated[
        EscapeMode,
        _advanced_field(detail="XML compliance: escape special characters in text content."),
    ] = EscapeMode.AUTO
    content_wrapping_mode: Annotated[WrapMode, _advanced_field()] = WrapMode.AUTO
    image_mode: Annotated[ImageRefMode, _advanced_field()] = ImageRefMode.PLACEHOLDER
    include_namespace: Annotated[bool, _advanced_field()] = False
    include_version: Annotated[bool, _advanced_field()] = True
    use_virtual_text: Annotated[
        bool,
        _advanced_field(detail="When True, the <text> wrapper is omitted whenever allowed."),
    ] = True
    label_mode: Annotated[LabelMode, _advanced_field()] = LabelMode.AUTO
    add_named_groups: Annotated[
        bool,
        _advanced_field(
            detail=(
                "When True, a plain GroupItem is emitted as a <group> element carrying its "
                "name and label, so the grouping survives a round trip. When False, the "
                "group is transparent and only its children are emitted."
            ),
        ),
    ] = False
    interpret_code_unknown_as_other: Annotated[
        bool,
        _advanced_field(
            detail="When False, CodeLanguageLabel.UNKNOWN maps to undefined; when True, to other.",
        ),
    ] = False


def _create_layer_token(
    *,
    item: NodeItem,
    params: DocLangParams,
) -> str:
    """Create `<layer value="..."/>` in element head."""
    if params.layer_mode == LayerMode.ALWAYS or (
        params.layer_mode == LayerMode.AUTO and item.content_layer != ContentLayer.BODY
    ):
        layer = item.content_layer
        # DocLang has no notes or invisible layer values; map them to the closest ones (lossy).
        if layer == ContentLayer.NOTES:
            layer = ContentLayer.FURNITURE
        elif layer == ContentLayer.INVISIBLE:
            layer = ContentLayer.BACKGROUND
        return DocLangVocabulary._create_selfclosing_token(
            token=DocLangToken.LAYER,
            attrs={DocLangAttributeKey.VALUE: layer.value},
        )
    return ""


def _create_label_token(*, value: str) -> str:
    """Emit `<label value="..."/>` for element head (e.g. code language)."""
    return DocLangVocabulary._create_selfclosing_token(
        token=DocLangToken.LABEL,
        attrs={DocLangAttributeKey.VALUE: _escape_xml_attr(value)},
    )


def _create_src_token(*, uri: str) -> str:
    """Emit `<src uri="..."/>` in the picture-specific body sequence (v0.6)."""
    return DocLangVocabulary._create_selfclosing_token(
        token=DocLangToken.SRC,
        attrs={DocLangAttributeKey.URI: _escape_xml_attr(uri)},
    )


def _image_src_uri(*, item: FloatingItem, doc: DoclingDocument, params: DocLangParams) -> str | None:
    """Return the ``<src>`` URI of the image of a floating item for the image mode, if any."""
    if params.image_mode in [ImageRefMode.REFERENCED, ImageRefMode.EMBEDDED] and item.image and item.image.uri:
        return str(item.image.uri)
    if params.image_mode == ImageRefMode.EMBEDDED and (img := item.get_image(doc)):
        buffer = BytesIO()
        _normalize_image_for_png(img).save(buffer, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('utf-8')}"
    return None


def _create_href_token(*, uri: str) -> str:
    """Emit `<href uri="..."/>` in element head."""
    return DocLangVocabulary._create_selfclosing_token(
        token=DocLangToken.HREF,
        attrs={DocLangAttributeKey.URI: _escape_xml_attr(uri)},
    )


def _text_item_hyperlink_uri(item: DocItem) -> str | None:
    if isinstance(item, TextItem) and item.hyperlink is not None:
        return hyperlink_uri(item.hyperlink)
    return None


def _shared_href(*, group: InlineGroup, doc: DoclingDocument) -> str | None:
    """Return the link shared by all runs of ``group``, if its enclosing element can carry it.

    An href applies to all content of its element, so it can move up to the
    element head only when every run, and the host's own text, has that link.
    """
    parent = group.parent.resolve(doc) if group.parent else None
    # A heading reads formatted-only content as flat text, so its runs must keep their links.
    # A host's own link covers only its own text: with none, there is nothing to write it on.
    if isinstance(parent, ListItem | InlineGroup | TitleItem | SectionHeaderItem):
        return None
    uris = {_text_item_hyperlink_uri(child.resolve(doc)) for child in group.children}
    if len(uris) != 1 or (uri := uris.pop()) is None:
        return None
    if isinstance(parent, TextItem) and parent.text and _text_item_hyperlink_uri(parent) != uri:
        return None
    return uri


def _meta_field_serialization_allowed(name: str, params: DocLangParams) -> bool:
    return (params.allowed_meta_names is None or name in params.allowed_meta_names) and (
        name not in params.blocked_meta_names
    )


def _element_head_prefix(
    *,
    item: DocItem,
    doc: DoclingDocument,
    params: DocLangParams,
    label_value: str | None = None,
    caption_text: str | None = None,
    custom_text: str | None = None,
    include_href: bool = True,
    href_uri: str | None = None,
    include_layer: bool = True,
    include_item_meta_head: bool = True,
    thread_id: str | None = None,
) -> str:
    """Emit element-head property elements in XSD order (label → thread → href → layer → location → caption → description → summary → custom)."""
    parts: list[str] = []
    if label_value:
        parts.append(_create_label_token(value=label_value))
    if thread_id:
        parts.append(DocLangVocabulary._create_threading_token(thread_id=thread_id))
    if include_href and (href_uri := href_uri or _text_item_hyperlink_uri(item)):
        parts.append(_create_href_token(uri=href_uri))
    if include_layer and (layer_token := _create_layer_token(item=item, params=params)):
        parts.append(layer_token)
    if params.add_location:
        if loc := _create_location_tokens_for_item(item=item, doc=doc, xres=params.xsize, yres=params.ysize):
            parts.append(loc)
    if caption_text:
        parts.append(caption_text)
    if include_item_meta_head:
        if (
            isinstance(item, FloatingItem)
            and item.meta
            and item.meta.description
            and _meta_field_serialization_allowed(MetaFieldName.DESCRIPTION, params)
        ):
            parts.append(
                _wrap(
                    text=_escape_text(item.meta.description.text, params),
                    wrap_tag=DocLangToken.DESCRIPTION.value,
                )
            )
        if item.meta and item.meta.summary and _meta_field_serialization_allowed(MetaFieldName.SUMMARY, params):
            parts.append(
                _wrap(
                    text=_escape_text(item.meta.summary.text, params),
                    wrap_tag=DocLangToken.SUMMARY.value,
                )
            )
    if custom_text:
        parts.append(custom_text)
    return "".join(parts)


def _serialize_floating_caption_head(
    *,
    item: FloatingItem,
    doc_serializer: BaseDocSerializer,
    doc: DoclingDocument,
    params: DocLangParams,
    **kwargs: Any,
) -> str:
    """Serialize the referenced captions for inclusion in the host element head."""
    if not params.add_referenced_caption:
        return ""
    cap_res = doc_serializer.serialize_captions(item=item, **kwargs)
    return cap_res.text or ""


def _resolve_satellites(
    *,
    refs: list[RefItem],
    doc_serializer: BaseDocSerializer,
    doc: DoclingDocument,
    **kwargs: Any,
) -> list[TextItem]:
    """Resolve caption or footnote references, skipping excluded ones."""
    excluded = doc_serializer.get_excluded_refs(**kwargs)
    return [sat for ref in refs if ref.cref not in excluded and isinstance(sat := ref.resolve(doc), TextItem)]


def _serialize_satellite(
    *,
    item: TextItem,
    tag: DocLangToken,
    content_type: ContentType,
    doc: DoclingDocument,
    params: DocLangParams,
    doc_serializer: BaseDocSerializer,
    **kwargs: Any,
) -> str:
    """Serialize a caption or footnote of a floating item as a standalone element.

    The element holds the item's head, its own text and its nested content (e.g. a field
    region), the latter serialized like any other child.
    """
    head = _element_head_prefix(item=item, doc=doc, params=params)
    content = ""
    if item.text and content_type in params.content_types:
        # escape first, so that a CDATA section ends up inside the direction wrapper
        content = doc_serializer.post_process(text=_escape_text(item.text, params), **kwargs)
    nested = ""
    if item.children and content_type in params.content_types:
        excluded = doc_serializer.get_excluded_refs(**kwargs)
        nested = ""
        for child_ref in item.children:
            child = child_ref.resolve(doc)
            # field containers are never in the label filter, and are exempt from the exclusion
            if child.self_ref in excluded and not isinstance(child, FieldRegionItem | FieldItem):
                continue
            nested += doc_serializer.serialize(item=child, **kwargs).text
    text = f"{head}{content}{nested}"
    return _wrap(text=text, wrap_tag=tag.value) if text else ""


def _first_leaf_prov(node: NodeItem, doc: DoclingDocument) -> ProvenanceItem | None:
    """The provenance of the first leaf item (one without children) below the node.

    Container items (e.g. field regions and items) are skipped, as they carry no location of
    their own in DocLang.
    """
    if not node.children:
        return node.prov[0] if isinstance(node, DocItem) and node.prov else None
    for child_ref in node.children:
        if (prov := _first_leaf_prov(child_ref.resolve(doc), doc)) is not None:
            return prov
    return None


def _top_left_bbox(prov: ProvenanceItem, doc: DoclingDocument) -> BoundingBox | None:
    """Return the provenance bbox in top-left origin, or ``None`` if the page height is unknown."""
    if prov.bbox.coord_origin == CoordOrigin.TOPLEFT:
        return prov.bbox
    page = doc.pages.get(prov.page_no)
    if page is None:
        return None
    return prov.bbox.to_top_left_origin(page_height=page.size.height)


def _satellite_placement(
    *,
    sat: DocItem,
    host: FloatingItem,
    doc: DoclingDocument,
) -> tuple[bool, tuple[int, float, float]] | None:
    """Place a satellite (footnote) relative to its host by layout.

    The satellite goes after the host if it sits on a later page, entirely below the
    host, or (when overlapping it vertically) entirely to its right; if it overlaps
    the host in both directions, if its bbox center is lower. Returns this decision
    together with the satellite's reading-order sort key, or ``None`` if the position
    cannot be determined. A satellite without provenance is placed by its first nested leaf item.
    """
    sat_prov = sat.prov[0] if sat.prov else _first_leaf_prov(sat, doc)
    if sat_prov is None or not host.prov:
        return None
    if (sat_bbox := _top_left_bbox(sat_prov, doc)) is None:
        return None
    key = (sat_prov.page_no, sat_bbox.t, sat_bbox.l)
    host_pages = [p.page_no for p in host.prov]
    if sat_prov.page_no < min(host_pages):
        return False, key
    if sat_prov.page_no > max(host_pages):
        return True, key
    host_prov = next((p for p in host.prov if p.page_no == sat_prov.page_no), None)
    if host_prov is None or (host_bbox := _top_left_bbox(host_prov, doc)) is None:
        return None
    # clearly above or below the host
    if sat_bbox.b <= host_bbox.t:
        return False, key
    if sat_bbox.t >= host_bbox.b:
        return True, key
    # beside the host
    if sat_bbox.r <= host_bbox.l:
        return False, key
    if sat_bbox.l >= host_bbox.r:
        return True, key
    # overlapping the host
    sat_y = (sat_bbox.t + sat_bbox.b) / 2
    host_y = (host_bbox.t + host_bbox.b) / 2
    return sat_y > host_y, key


def _serialize_floating_satellites(
    *,
    item: FloatingItem,
    doc_serializer: BaseDocSerializer,
    doc: DoclingDocument,
    params: DocLangParams,
    **kwargs: Any,
) -> tuple[list[SerializationResult], list[SerializationResult]]:
    """Serialize the footnotes of a floating item.

    Footnotes become ``<footnote>`` elements. Each is placed before or after the host
    by layout (see ``_satellite_placement``), and sorted in reading order (page, top,
    left) on either side. Footnotes without a determinable position go after the host.

    Returns the ``(before, after)`` serialization results.
    """
    if not params.add_referenced_footnote:
        return [], []
    unplaced: list[SerializationResult] = []
    before: list[tuple[tuple[int, float, float], SerializationResult]] = []
    after: list[tuple[tuple[int, float, float], SerializationResult]] = []
    for ftn in _resolve_satellites(refs=item.footnotes, doc_serializer=doc_serializer, doc=doc, **kwargs):
        text = _serialize_satellite(
            item=ftn,
            tag=DocLangToken.FOOTNOTE,
            content_type=ContentType.REF_FOOTNOTE,
            doc=doc,
            params=params,
            doc_serializer=doc_serializer,
            **kwargs,
        )
        if not text:
            continue
        res = create_ser_result(text=text, span_source=ftn)
        if (placement := _satellite_placement(sat=ftn, host=item, doc=doc)) is None:
            unplaced.append(res)
        else:
            goes_after, key = placement
            (after if goes_after else before).append((key, res))

    before.sort(key=lambda x: x[0])
    after.sort(key=lambda x: x[0])
    return [res for _, res in before], [res for _, res in after] + unplaced


def _element_label_for_serialization(
    *,
    raw_label: str | None,
    params: DocLangParams,
) -> str | None:
    """Resolve element-head ``<label>`` emission per ``params.label_mode``."""
    if params.label_mode == LabelMode.ALWAYS:
        return raw_label if raw_label is not None else _DOCLANG_LABEL_UNDEFINED
    # AUTO: emit only when a label is present and not ``undefined``.
    if raw_label is None or raw_label == _DOCLANG_LABEL_UNDEFINED:
        return None
    return raw_label


def _picture_classification_label_value(item: PictureItem) -> str | None:
    """Picture type label for element head (raw ``class_name`` from the main prediction)."""
    if item.meta and item.meta.classification:
        class_name = item.meta.classification.get_main_prediction().class_name
        return _picture_classification_label_to_doclang(class_name)
    return None


def _serialize_item_custom_head(
    *,
    item: NodeItem,
    doc_serializer: BaseDocSerializer,
    params: DocLangParams,
    **kwargs: Any,
) -> str:
    """Serialize item meta as ``<custom>`` for element head (v0.5)."""
    if not isinstance(item, DocItem) or not item.meta:
        return ""
    meta_res = doc_serializer.serialize_meta(item=item, **kwargs)
    return meta_res.text or ""


def _get_delim(*, params: DocLangParams) -> str:
    """Return record delimiter based on ``pretty_indentation``."""
    return "" if params.pretty_indentation is None else "\n"


_XML_10_ILLEGAL_CHARACTER_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\uD800-\uDFFF\uFFFE\uFFFF]")


def _replace_xml_illegal_character(match: re.Match[str]) -> str:
    """Return a visible representation for an XML 1.0-illegal character."""
    return f"[U+{ord(match.group()):04X}]"


_XML_WHITESPACE_RUN_RE = re.compile(r"[ \t\r\n]+")


def _escape_text(text: str, params: DocLangParams, *, wrap_multiline: bool = True) -> str:
    """Escape text for DocLang while preserving XML 1.0 validity.

    In ``WrapMode.AUTO``, text goes in ``<content>`` where DocLang's whitespace rules would change
    its reading: edge whitespace, or whitespace other than single spaces. With
    ``wrap_multiline=False``, only edge whitespace triggers the wrapper (for foreign markup).
    """
    text = _XML_10_ILLEGAL_CHARACTER_RE.sub(_replace_xml_illegal_character, text)
    do_wrap = params.content_wrapping_mode == WrapMode.ALWAYS or (
        params.content_wrapping_mode == WrapMode.AUTO
        and (text != text.strip() or (wrap_multiline and _COLLAPSIBLE_WHITESPACE_RE.search(text) is not None))
    )
    if params.escape_mode == EscapeMode.ALWAYS or (
        params.escape_mode == EscapeMode.AUTO and any(c in text for c in ['"', "'", "&", "<", ">"])
    ):
        # A CDATA section cannot contain its closing delimiter. Split such text
        # across adjacent CDATA sections while preserving the exact characters.
        text = f"<![CDATA[{text.replace(']]>', ']]]]><![CDATA[>')}]]>"
    if do_wrap:
        # text = f'<{el_str} xml:space="preserve">{text}</{el_str}>'
        text = _wrap(text=text, wrap_tag=DocLangToken.CONTENT.value)
    return text


_CDATA_SECTION_RE = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.DOTALL)


def _unescape_text(text: str) -> str:
    """Return the characters that ``_escape_text`` output reads as.

    Drops the ``<content>`` wrapper and the CDATA delimiters, so that properties of the text
    itself (e.g. its direction) are not skewed by the escaping markup.
    """
    open_tag = f"<{DocLangToken.CONTENT.value}>"
    close_tag = f"</{DocLangToken.CONTENT.value}>"
    if text.startswith(open_tag) and text.endswith(close_tag):
        text = text[len(open_tag) : -len(close_tag)]
    return _CDATA_SECTION_RE.sub(lambda m: m.group(1), text)


def _collapse_whitespace(node: Node) -> None:
    """Collapse whitespace runs outside ``<content>`` to one space, which reads the same."""
    for child in node.childNodes:
        if isinstance(child, Text):
            child.data = _XML_WHITESPACE_RUN_RE.sub(" ", child.data)
        elif isinstance(child, Element) and child.tagName not in {
            DocLangToken.CONTENT.value,
            DocLangToken.CUSTOM.value,
        }:
            _collapse_whitespace(child)


def _pretty_print(root: Element, indent: str) -> str:
    """Indent the element structure of ``root``, keeping each text block body on one line.

    Unlike ``toprettyxml``, this never breaks a line inside a text block, where DocLang reads
    a line break as a space (e.g. ``2<superscript>nd</superscript>`` must not become ``2 nd``).
    """
    _collapse_whitespace(root)
    lines: list[str] = []

    def inline(nodes: list[Node]) -> str:
        # Edge whitespace of a text block is ignored, so trimming it is lossless.
        return "".join(node.toxml() for node in nodes).strip(" ")

    def write(el: Element, depth: int) -> None:
        pad = indent * depth
        attrs = "".join(f' {key}="{_escape_xml_attr(val)}"' for key, val in el.attributes.items())
        if not el.childNodes:
            lines.append(f"{pad}<{el.tagName}{attrs}/>")
            return
        open_tag, close_tag = f"<{el.tagName}{attrs}>", f"</{el.tagName}>"
        nodes = list(el.childNodes)
        if el.tagName not in _RAW_TEXT_TAGS and not any(isinstance(node, Element) for node in nodes):
            # Text only, e.g. a custom field value: written as is.
            lines.append(f"{pad}{open_tag}{''.join(node.toxml() for node in nodes)}{close_tag}")
            return
        if el.tagName in _RAW_TEXT_TAGS:
            head: list[Element] = []
            while nodes and (
                (isinstance(nodes[0], Text) and not nodes[0].data.strip(" "))
                or (isinstance(nodes[0], Element) and nodes[0].tagName in _ELEMENT_HEAD_TAGS)
            ):
                if isinstance(first := nodes.pop(0), Element):
                    head.append(first)
            if not head:
                lines.append(f"{pad}{open_tag}{inline(nodes)}{close_tag}")
                return
            lines.append(f"{pad}{open_tag}")
            for head_el in head:
                write(head_el, depth + 1)
            if body := inline(nodes):
                lines.append(f"{pad}{indent}{body}")
            lines.append(f"{pad}{close_tag}")
            return
        lines.append(f"{pad}{open_tag}")
        # Unwrapped text in a container (a virtual <text>) is a text block of its own.
        # Inline <code> and <formula> belong to it too, written flat (see _is_virtual_text).
        segment: list[Node] = []
        for node in [*nodes, None]:
            if node is not None and _is_virtual_text_part(node):
                segment.append(node)
                continue
            if _is_virtual_text(segment):
                lines.append(f"{pad}{indent}{inline(segment)}")
            else:
                for block in segment:
                    if isinstance(block, Element):
                        write(block, depth + 1)
            segment = []
            if isinstance(node, Element):
                write(node, depth + 1)
            elif node is not None:
                lines.append(f"{pad}{indent}{node.toxml()}")
        lines.append(f"{pad}{close_tag}")

    write(root, 0)
    return "\n".join(lines)


def _list_item_segment_sibling(child: NodeItem) -> bool:
    """True when ``child`` is serialized as a sibling in the same ``<ldiv>`` segment."""
    return isinstance(child, ListGroup | PictureItem)


def _list_item_has_segment_siblings(*, item: ListItem, doc: DoclingDocument) -> bool:
    """True when markup besides the list item text is emitted in the same ldiv segment."""
    for child_ref in item.children:
        if _list_item_segment_sibling(child_ref.resolve(doc)):
            return True
    parent = item.parent.resolve(doc) if item.parent else None
    if isinstance(parent, ListGroup):
        seen_self = False
        for child_ref in parent.children:
            child = child_ref.resolve(doc)
            if child is item:
                seen_self = True
                continue
            if seen_self and isinstance(child, ListGroup):
                return True
    return False


class DocLangListSerializer(BaseModel, BaseListSerializer):
    """DocLang-specific list serializer."""

    indent: int = 4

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
        """Serialize a ``ListGroup`` into DocLang markup.

        This emits list containers (``<ordered_list>``/``<unordered_list>``) and
        serializes children explicitly. Nested ``ListGroup`` items are emitted as
        siblings, and individual list items are not wrapped here. The text
        serializer is responsible for wrapping list item content (as
        ``<ldiv>``), so this serializer remains agnostic of item types.

        Args:
            item: The list group to serialize.
            doc_serializer: The document-level serializer to delegate nested items.
            doc: The document that provides item resolution.
            list_level: Current nesting depth (0-based).
            is_inline_scope: Whether serialization happens in an inline context.
            visited: Set of already visited item refs to avoid cycles.
            **kwargs: Additional serializer parameters forwarded to ``DocLangParams``.

        Returns:
            A ``SerializationResult`` containing serialized text and metadata.
        """
        my_visited = visited if visited is not None else set()
        params = DocLangParams(**kwargs)

        # Build list children explicitly. Requirements:
        # 1) <list ordered="true|false"></list> can be children of lists.
        # 2) Do NOT wrap nested lists into <ldiv>, even if they are
        #    children of a ListItem in the logical structure.
        # 3) Still ensure structural wrappers are preserved even when
        #    content is suppressed (e.g., add_content=False).
        item_results: list[SerializationResult] = []
        child_segments: list[tuple[str, int | None]] = []

        excluded = doc_serializer.get_excluded_refs(**kwargs)
        children = [child_ref.resolve(doc) for child_ref in item.children]
        # Index of the first list entry; 0 (no leading children) if there is none.
        first_entry = next((i for i, ch in enumerate(children) if isinstance(ch, ListItem | ListGroup)), 0)

        # Non-list-item children before the first entry are emitted before the
        # <list> so they keep their reading order. Only for top-level lists: in a
        # nested list they would land inside the parent <list>.
        leading_segments: list[tuple[str, int | None]] = []
        if list_level == 0:
            for child in children[:first_entry]:
                if child.self_ref in my_visited or child.self_ref in excluded:
                    continue
                my_visited.add(child.self_ref)
                lead_res = doc_serializer.serialize(
                    item=child,
                    is_inline_scope=is_inline_scope,
                    visited=my_visited,
                    **kwargs,
                )
                if lead_res.text:
                    leading_segments.append((lead_res.text, _primary_page_no(child)))
                item_results.append(lead_res)

        for child in children:
            # If a nested list group is present directly under this list group,
            # emit it as a sibling (no <list_item> wrapper).
            if isinstance(child, ListGroup):
                if child.self_ref in my_visited or child.self_ref in excluded:
                    continue
                my_visited.add(child.self_ref)
                sub_res = doc_serializer.serialize(
                    item=child,
                    list_level=list_level + 1,
                    is_inline_scope=is_inline_scope,
                    visited=my_visited,
                    **kwargs,
                )
                if sub_res.text:
                    child_segments.append((sub_res.text, None))
                item_results.append(sub_res)
                continue

            # Normal case: ListItem under ListGroup. Other non-item children are
            # emitted after the list by the document serializer (see #794).
            if not isinstance(child, ListItem):
                continue
            if child.self_ref in my_visited or child.self_ref in excluded:
                continue

            my_visited.add(child.self_ref)

            # Serialize the list item content; wrapping is handled by the text
            # serializer (as <ldiv>), not here.
            child_res = doc_serializer.serialize(
                item=child,
                list_level=list_level + 1,
                is_inline_scope=is_inline_scope,
                visited=my_visited,
                **kwargs,
            )
            item_results.append(child_res)
            if child_res.text:
                child_segments.append((child_res.text, _primary_page_no(child)))

            # After the <ldiv>, append nested lists and pictures (children of this
            # ListItem) as siblings at the same level (not wrapped in <ldiv>).
            for subref in child.children:
                sub = subref.resolve(doc)
                if not _list_item_segment_sibling(sub):
                    continue
                if sub.self_ref in my_visited or sub.self_ref in excluded:
                    continue
                my_visited.add(sub.self_ref)
                sub_res = doc_serializer.serialize(
                    item=sub,
                    list_level=list_level + 1,
                    is_inline_scope=is_inline_scope,
                    visited=my_visited,
                    **kwargs,
                )
                if sub_res.text:
                    child_segments.append((sub_res.text, _primary_page_no(sub) if isinstance(sub, DocItem) else None))
                item_results.append(sub_res)

        delim = _get_delim(params=params)
        if params.add_page_break:
            first_page = next((page_no for _, page_no in child_segments if page_no is not None), None)
            leading = _join_with_page_breaks(doc_serializer, leading_segments, next_page=first_page, delim=delim)
        else:
            leading = "".join(f"{text}{delim}" for text, _ in leading_segments)
        if not child_segments:
            return create_ser_result(text=leading, span_source=item_results)

        first_child = children[first_entry] if children else None
        ordered = isinstance(first_child, ListItem) and first_child.enumerated
        list_close = f"</{DocLangToken.LIST.value}>"
        # A list is split into threaded per-page blocks only to place page breaks
        # between them; without page breaks it stays one block.
        spans_pages = params.add_page_break and any(
            child_segments[i][1] is not None
            and child_segments[i + 1][1] is not None
            and child_segments[i][1] != child_segments[i + 1][1]
            for i in range(len(child_segments) - 1)
        )

        if not spans_pages:
            child_texts = [text for text, _ in child_segments if text]
            text_res = delim.join(child_texts)
            text_res = f"{text_res}{delim}"
            open_token = (
                DocLangVocabulary._create_list_token(ordered=True)
                if ordered
                else DocLangVocabulary._create_list_token(ordered=False)
            )
            text_res = _wrap_token(text=text_res, open_token=open_token)
            return create_ser_result(text=f"{leading}{text_res}", span_source=item_results)

        thread_id = _allocate_thread_id(doc_serializer, item)
        out_parts: list[str] = []
        current_block: list[str] = []
        current_page: int | None = None
        for text, page_no in child_segments:
            if current_block and page_no is not None and current_page is not None and page_no != current_page:
                list_open = DocLangVocabulary._create_list_token(
                    ordered=ordered
                ) + DocLangVocabulary._create_threading_token(thread_id=thread_id)
                block_text = delim.join(current_block)
                out_parts.append(f"{list_open}{block_text}{delim}{list_close}")
                pb = _PageBreakNode(
                    self_ref=f"#/pb/{len(out_parts)}",
                    prev_page=current_page,
                    next_page=page_no,
                )
                _suppress_document_page_break(
                    doc_serializer,
                    prev_page=current_page,
                    next_page=page_no,
                )
                out_parts.append(_create_page_break_markup(pb))
                current_block = []
            if text:
                current_block.append(text)
            if page_no is not None:
                current_page = page_no

        if current_block:
            list_open = DocLangVocabulary._create_list_token(
                ordered=ordered
            ) + DocLangVocabulary._create_threading_token(thread_id=thread_id)
            block_text = delim.join(current_block)
            out_parts.append(f"{list_open}{block_text}{delim}{list_close}")

        return create_ser_result(text=leading + "".join(out_parts), span_source=item_results)


class DocLangTextSerializer(BaseModel, BaseTextSerializer):
    """DocLang-specific text item serializer using `<location>` tokens."""

    @override
    def serialize(
        self,
        *,
        item: "TextItem",
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a text item to DocLang format.

        Handles multi-provenance items by splitting them into per-provenance items,
        serializing each separately, and merging the results.

        Args:
            item: The text item to serialize.
            doc_serializer: The document serializer instance.
            doc: The DoclingDocument being serialized.
            visited: Set of already visited item references.
            **kwargs: Additional keyword arguments.

        Returns:
            SerializationResult containing the serialized text and span mappings.
        """
        if len(item.prov) > 1 and not isinstance(item, ListItem):
            # Split multi-provenance items into per-provenance fragments linked by
            # a shared thread_id; insert page breaks when page_no changes.
            # List items are not split here; cross-page lists are handled at list-group level.
            params = DocLangParams(**kwargs)
            thread_id = _allocate_thread_id(doc_serializer, item)
            res: list[SerializationResult] = []
            for idp, prov_ in enumerate(item.prov):
                item_ = copy.deepcopy(item)
                # Use a copy of the fragment's provenance: rebasing `charspan`
                # below must not write through to the document being serialized,
                # or a second serialization emits the first fragment everywhere.
                item_.prov = [copy.deepcopy(prov_)]
                item_.text = item.orig[prov_.charspan[0] : prov_.charspan[1]]  # it must be `orig`, not `text` here!
                item_.orig = item.orig[prov_.charspan[0] : prov_.charspan[1]]

                item_.prov[0].charspan = (0, len(item_.orig))

                # marker field should be cleared on subsequent split parts
                if idp > 0 and isinstance(item_, ListItem):
                    item_.marker = ""

                tres: SerializationResult = self._serialize_single_item(
                    item=item_,
                    doc_serializer=doc_serializer,
                    doc=doc,
                    visited=visited,
                    is_inline_scope=is_inline_scope,
                    thread_id=thread_id,
                    include_caption_head=idp == 0,
                    **kwargs,
                )
                res.append(tres)

            out_parts: list[str] = []
            for idp, tres in enumerate(res):
                if idp > 0 and params.add_page_break and item.prov[idp - 1].page_no != item.prov[idp].page_no:
                    pb = _PageBreakNode(
                        self_ref=f"#/pb/{idp}",
                        prev_page=item.prov[idp - 1].page_no,
                        next_page=item.prov[idp].page_no,
                    )
                    _suppress_document_page_break(
                        doc_serializer,
                        prev_page=item.prov[idp - 1].page_no,
                        next_page=item.prov[idp].page_no,
                    )
                    out_parts.append(_create_page_break_markup(pb))
                out_parts.append(tres.text)
            return create_ser_result(text="".join(out_parts), span_source=res)

        else:
            return self._serialize_single_item(
                item=item,
                doc_serializer=doc_serializer,
                doc=doc,
                visited=visited,
                is_inline_scope=is_inline_scope,
                **kwargs,
            )

    def _should_skip_location_for_list_item(self, *, item: ListItem, doc: DoclingDocument) -> bool:
        """Check if location tokens should be skipped for a ListItem.

        Returns True if the ListItem has empty text, provenance, and its first
        child is an InlineGroup (which will handle location tokens itself).
        """
        if not item.text and item.prov and item.children:
            first_child_ref = item.children[0]
            first_child_item = first_child_ref.resolve(doc)
            return isinstance(first_child_item, InlineGroup)
        return False

    def _list_item_has_segment_siblings(self, *, item: ListItem, doc: DoclingDocument) -> bool:
        """True when markup besides the list item text is emitted in the same ldiv segment."""
        return _list_item_has_segment_siblings(item=item, doc=doc)

    def _determine_list_item_wrapper(
        self, *, item: ListItem, doc: DoclingDocument, use_virtual_text: bool = True
    ) -> tuple[str | None, DocLangToken | None]:
        """Determine the wrapper token for a ListItem.

        Args:
            item: The ListItem to determine wrapper for.
            doc: The document containing the item.
            use_virtual_text: If True, omit ``<text>`` when the ldiv segment contains
                only that text (DocLang v0.4 virtual text mode).

        Returns:
            Tuple of (wrap_open_token, tok) where wrap_open_token is the opening tag
            string or None, and tok is the DocLangToken or None.
        """
        if item.text:
            if (
                use_virtual_text
                and _text_item_hyperlink_uri(item) is None
                and not self._list_item_has_segment_siblings(item=item, doc=doc)
            ):
                return None, None
            tok = DocLangToken.TEXT
            return f"<{tok.value}>", tok
        elif not item.text and item.prov and item.children:
            # Check if first child is InlineGroup (rich text case)
            first_child_ref = item.children[0]
            first_child_item = first_child_ref.resolve(doc)
            if isinstance(first_child_item, InlineGroup):
                # First child is InlineGroup: don't wrap, let InlineGroup handle it
                # InlineSerializer will use parent ListItem's provenance for location tokens
                return None, None
            else:
                # Other children with bbox: wrap in <group>
                tok = DocLangToken.GROUP
                return f"<{tok.value}>", tok
        else:
            return None, None

    def _serialize_single_item(  # noqa: C901
        self,
        *,
        item: "TextItem",
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,
        thread_id: str | None = None,
        include_caption_head: bool = True,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a ``TextItem`` into DocLang markup.

        Depending on parameters, emits meta blocks, location tokens, and the
        item's textual content (prefixing code language for ``CodeItem``). For
        floating items, the captions go in the element head and the footnotes
        are emitted around it (see
        ``_serialize_floating_satellites``). The result can be wrapped in a tag
        derived from the item's label when applicable.

        Args:
            item: The text-like item to serialize.
            doc_serializer: The document-level serializer for delegating nested items.
            doc: The document used to resolve references and children.
            visited: Set of already visited item refs to avoid cycles.
            **kwargs: Additional serializer parameters forwarded to ``DocLangParams``.

        Returns:
            A ``SerializationResult`` with the serialized text and span source.
        """
        my_visited = visited if visited is not None else set()
        params = DocLangParams(**kwargs)

        # Determine wrapper open-token for this item using DocLang vocabulary.
        # - TitleItem: use <heading level="1"> ... </heading>.
        # - SectionHeaderItem: use <heading level="N+1"> ... </heading> where N is SectionHeaderItem.level.
        # - Other text-like items: map the label to an DocLangToken; for
        #   list items, this maps to <ldiv> and keeps the text serializer
        #   free of type-based special casing.
        wrap_open_token: str | None
        tok: DocLangToken | None = None
        if isinstance(item, TitleItem):
            wrap_open_token = DocLangVocabulary._create_heading_token(level=1)
        elif isinstance(item, SectionHeaderItem):
            # Clamp like the HTML serializer does: SectionHeaderItem.level goes
            # up to 100 and the +1 shift (level 1 is the title) would otherwise
            # push legitimate level-6 headings past the heading vocabulary.
            wrap_open_token = DocLangVocabulary._create_heading_token(level=min(item.level + 1, 6))
        elif isinstance(item, ListItem):
            wrap_open_token, tok = self._determine_list_item_wrapper(
                item=item, doc=doc, use_virtual_text=params.use_virtual_text
            )
        elif isinstance(item, CodeItem):
            tok = DocLangToken.CODE
            wrap_open_token = f"<{tok.value}>"
        elif isinstance(item, TextItem) and item.label in [
            DocItemLabel.CHECKBOX_SELECTED,
            DocItemLabel.CHECKBOX_UNSELECTED,
        ]:
            if item.parent and isinstance((parent_item := item.parent.resolve(doc)), TextItem) and not parent_item.text:
                # skip re-wrapping if already in a text item
                wrap_open_token = None
            else:
                tok = DocLangToken.TEXT
                wrap_open_token = f"<{tok.value}>"
        elif isinstance(item, TextItem) and item.label == DocItemLabel.CAPTION:
            # v0.5: <caption> is only valid in a host element head, not top-level.
            tok = DocLangToken.TEXT
            wrap_open_token = f"<{tok.value}>"
        elif isinstance(item, TextItem) and (
            tok := {
                DocItemLabel.FIELD_KEY: DocLangToken.FIELD_KEY,
                DocItemLabel.FIELD_VALUE: DocLangToken.FIELD_VALUE,
                DocItemLabel.FIELD_HEADING: DocLangToken.FIELD_HEADING,
                DocItemLabel.FIELD_HINT: DocLangToken.FIELD_HINT,
                DocItemLabel.MARKER: DocLangToken.MARKER,
            }.get(item.label)
        ):
            wrap_open_token = f"<{tok.value}>"
            if isinstance(item, FieldValueItem) and item.kind != "read_only":
                wrap_open_token = f'<{tok.value} class="{item.kind}">'
            elif isinstance(item, FieldHeadingItem):
                wrap_open_token = DocLangVocabulary._create_field_heading_token(level=item.level)
        elif isinstance(item, TextItem) and (
            item.label
            in [  # FIXME: Catch all ...
                DocItemLabel.EMPTY_VALUE,  # FIXME: this might need to become a FormItem with only a value key!
                DocItemLabel.HANDWRITTEN_TEXT,
                DocItemLabel.PARAGRAPH,
                DocItemLabel.REFERENCE,
                DocItemLabel.GRADING_SCALE,
            ]
        ):
            tok = DocLangToken.TEXT
            wrap_open_token = f"<{tok.value}>"
        else:
            label_value = str(item.label)
            try:
                tok = DocLangToken(label_value)
                wrap_open_token = f"<{tok.value}>"
            except ValueError:
                raise ValueError(f"Unsupported DocLang token for label '{label_value}'")

        parts: list[str] = []

        # For ListItems, emit <ldiv> as a separate delimiter element before content
        ldiv_element = ""
        if isinstance(item, ListItem):
            if item.marker:
                marker_text = _escape_text(item.marker, params)
                marker_element = _wrap(text=marker_text, wrap_tag=DocLangToken.MARKER.value)
                ldiv_element = _wrap(text=marker_element, wrap_tag=DocLangToken.LDIV.value)
            else:
                # Empty ldiv (self-closing)
                ldiv_element = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.LDIV)

        custom_head = _serialize_item_custom_head(item=item, doc_serializer=doc_serializer, params=params, **kwargs)

        # Skip adding location tokens if this is a ListItem with InlineGroup child
        # (InlineSerializer will handle location tokens using parent's provenance)
        skip_location = isinstance(item, ListItem) and self._should_skip_location_for_list_item(item=item, doc=doc)

        code_label: str | None = None
        if isinstance(item, CodeItem):
            code_label = _element_label_for_serialization(
                raw_label=_code_language_label_to_doclang(
                    item.code_language,
                    interpret_unknown_as_other=params.interpret_code_unknown_as_other,
                ),
                params=params,
            )

        caption_head = ""
        if include_caption_head and isinstance(item, FloatingItem):
            caption_head = _serialize_floating_caption_head(
                item=item, doc_serializer=doc_serializer, doc=doc, params=params, **kwargs
            )

        # An href applies to all content of its element. A linked run needs its own
        # element head, unless the enclosing element carries the link (_shared_href).
        href_uri = _text_item_hyperlink_uri(item)
        parent_group = item.parent.resolve(doc) if is_inline_scope and item.parent else None
        if isinstance(parent_group, InlineGroup) and href_uri == _shared_href(group=parent_group, doc=doc):
            href_uri = None
        first_child = item.children[0].resolve(doc) if item.children else None
        # A host of runs carries a link only if all its content shares it.
        runs_href = _shared_href(group=first_child, doc=doc) if isinstance(first_child, InlineGroup) else None
        head_href = runs_href if isinstance(first_child, InlineGroup) else href_uri
        include_href = head_href is not None
        if not skip_location:
            # An inline run is located through its host.
            head_params = params.model_copy()
            head_params.add_location = params.add_location and not is_inline_scope
            parts.append(
                _element_head_prefix(
                    item=item,
                    doc=doc,
                    params=head_params,
                    label_value=code_label,
                    caption_text=caption_head or None,
                    custom_text=custom_head or None,
                    include_href=include_href,
                    href_uri=head_href,
                    # An inline run inherits its host's layer; a head token here is invalid mid-content.
                    include_layer=not is_inline_scope,
                    thread_id=thread_id,
                )
            )
        else:
            if code_label:
                parts.append(_create_label_token(value=code_label))
            if thread_id:
                parts.append(DocLangVocabulary._create_threading_token(thread_id=thread_id))
            if head_href:
                parts.append(_create_href_token(uri=head_href))
            if layer_token := _create_layer_token(item=item, params=params):
                parts.append(layer_token)
            if custom_head:
                parts.append(custom_head)

        text_part = ""
        if (
            (isinstance(item, CodeItem) and ContentType.TEXT_CODE in params.content_types)
            or (isinstance(item, FormulaItem) and ContentType.TEXT_FORMULA in params.content_types)
            or (not isinstance(item, CodeItem | FormulaItem) and ContentType.TEXT_OTHER in params.content_types)
        ):
            first_child_item = first_child
            if isinstance(first_child_item, InlineGroup):
                # Only serialize the first child (InlineGroup) as the text content
                # Other children are hierarchical subordinates and will be serialized separately.
                # The item's own text, when present, precedes the runs within the same element:
                # emitting the runs as siblings instead yields invalid DocLang and loses content.
                inline_part = doc_serializer.serialize(item=first_child_item, visited=my_visited, **kwargs).text
                if item.text:
                    own_part = _escape_text(item.text, params)
                    own_part = doc_serializer.post_process(
                        text=own_part,
                        formatting=item.formatting,
                        hyperlink=None,
                        **kwargs,
                    )
                    if item.label == DocItemLabel.HANDWRITTEN_TEXT:
                        own_part = _wrap(text=own_part, wrap_tag=DocLangToken.HANDWRITING.value)
                    elif item.label in [
                        DocItemLabel.CHECKBOX_SELECTED,
                        DocItemLabel.CHECKBOX_UNSELECTED,
                    ]:
                        # Add checkbox token before the text
                        checkbox_token = DocLangVocabulary._create_checkbox_token(
                            selected=(item.label == DocItemLabel.CHECKBOX_SELECTED)
                        )
                        own_part = checkbox_token + own_part
                    if href_uri and runs_href is None:
                        own_part = _wrap(
                            text=_create_href_token(uri=href_uri) + own_part, wrap_tag=DocLangToken.TEXT.value
                        )
                    # Join with a plain space rather than the pretty-printing delimiter:
                    # own_part and inline_part are two runs of the same inline flow, so
                    # they need a real word boundary even in minimized (non-pretty) output.
                    text_part = " ".join([p for p in (own_part, inline_part) if p])
                else:
                    text_part = inline_part
            elif item.children and not item.text:
                # Serialize all children as text content
                sub_parts: list[str] = []
                for child_ref in item.children:
                    child_item = child_ref.resolve(doc)
                    if isinstance(item, ListItem) and _list_item_segment_sibling(child_item):
                        continue
                    sub_parts.append(doc_serializer.serialize(item=child_item, visited=my_visited, **kwargs).text)
                text_part = ("" if is_inline_scope else _get_delim(params=params)).join(sub_parts)
            else:
                text_part = _escape_text(item.text, params)
                text_part = doc_serializer.post_process(
                    text=text_part,
                    formatting=item.formatting,
                    hyperlink=None,
                    **kwargs,
                )
                if item.label == DocItemLabel.HANDWRITTEN_TEXT:
                    text_part = _wrap(text=text_part, wrap_tag=DocLangToken.HANDWRITING.value)
                elif item.label in [
                    DocItemLabel.CHECKBOX_SELECTED,
                    DocItemLabel.CHECKBOX_UNSELECTED,
                ]:
                    # Add checkbox token before the text
                    checkbox_token = DocLangVocabulary._create_checkbox_token(
                        selected=(item.label == DocItemLabel.CHECKBOX_SELECTED)
                    )
                    text_part = checkbox_token + text_part

            if text_part:
                parts.append(text_part)

        text_res = "".join(parts)

        # Special handling for ListItems with suppress_empty_elements
        if isinstance(item, ListItem) and params.suppress_empty_elements and not text_res:
            # Empty ListItem with suppression: emit nothing (not even ldiv)
            # This allows the list serializer to detect all-empty lists and suppress them
            return create_ser_result(text="", span_source=item)

        if is_inline_scope and href_uri and not text_part:
            # A linked run whose content is excluded leaves nothing to link.
            return create_ser_result(text="", span_source=item)

        if wrap_open_token is not None and not (
            is_inline_scope
            and href_uri is None
            and item.label
            in {
                DocItemLabel.TEXT,
                DocItemLabel.HANDWRITTEN_TEXT,
                DocItemLabel.CHECKBOX_SELECTED,
                DocItemLabel.CHECKBOX_UNSELECTED,
            }
        ):
            if text_res or not params.suppress_empty_elements:
                text_res = _wrap_token(text=text_res, open_token=wrap_open_token)
                if isinstance(item, FieldHeadingItem):
                    text_res = _wrap_in_field_region_if_needed(text=text_res, item=item, doc=doc)
                elif item.label in (DocItemLabel.FIELD_KEY, DocItemLabel.FIELD_VALUE):
                    text_res = _wrap_field_kv_markup_if_needed(text=text_res, item=item, doc=doc)

        if include_caption_head and isinstance(item, FloatingItem) and not is_inline_scope:
            before, after = _serialize_floating_satellites(
                item=item, doc_serializer=doc_serializer, doc=doc, params=params, **kwargs
            )
            if before or after:
                # Wrap the host with its satellites so that they can be re-attached on deserialization.
                text_res = _wrap(
                    text="".join(r.text for r in before) + text_res + "".join(r.text for r in after),
                    wrap_tag=DocLangToken.GROUP.value,
                )

        # Prepend ldiv element for ListItems (it's a delimiter, not a wrapper)
        if ldiv_element:
            text_res = ldiv_element + text_res

        return create_ser_result(text=text_res, span_source=item)


class DocLangMetaSerializer(BaseModel, BaseMetaSerializer):
    """DocLang-specific meta serializer."""

    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """DocLang-specific meta serializer."""
        params = DocLangParams(**kwargs)

        elem_delim = ""
        texts = (
            [
                tmp
                for key in (list(item.meta.__class__.model_fields) + list(item.meta.get_custom_part()))
                if (
                    (params.allowed_meta_names is None or key in params.allowed_meta_names)
                    and (key not in params.blocked_meta_names)
                    and (tmp := self._serialize_meta_field(item.meta, key, params))
                )
            ]
            if item.meta
            else []
        )
        if texts:
            texts.insert(0, f"<{DocLangToken.CUSTOM.value}>")
            texts.append(f"</{DocLangToken.CUSTOM.value}>")
        return create_ser_result(
            text=elem_delim.join(texts),
            span_source=item if isinstance(item, DocItem) else [],
        )

    def _serialize_custom_value(self, *, tag: str, value: Any, params: DocLangParams, nested: bool = False) -> str:
        """Serialize a custom field value: dicts as child elements, lists as repeated elements."""
        if isinstance(value, dict):
            inner = "".join(
                self._serialize_custom_value(tag=str(k), value=v, params=params, nested=True) for k, v in value.items()
            )
            return _wrap(text=inner, wrap_tag=tag)
        if isinstance(value, (list, tuple)):
            return "".join(self._serialize_custom_value(tag=tag, value=v, params=params, nested=nested) for v in value)
        return _wrap(text=_escape_text(str(value or ""), params, wrap_multiline=not nested), wrap_tag=tag)

    def _serialize_meta_field(self, meta: BaseMeta, name: str, params: DocLangParams) -> str | None:
        if (field_val := getattr(meta, name)) is not None:
            if name in {MetaFieldName.SUMMARY, MetaFieldName.DESCRIPTION}:
                # Emitted as native element-head ``<summary>`` / ``<description>``.
                return None
            elif name == MetaFieldName.CLASSIFICATION:
                # Picture classification is emitted as <label value="..."/> in element head.
                return None
            elif name == MetaFieldName.MOLECULE and isinstance(field_val, MoleculeMetaField):
                txt = _wrap(text=_escape_text(field_val.smi, params), wrap_tag=_DOCLANG_META_TAG_SMILES)
            elif name == MetaFieldName.TABULAR_CHART and isinstance(field_val, TabularChartMetaField):
                # suppressing tabular chart serialization
                return None
            # elif tmp := str(field_val or ""):
            #     txt = tmp
            elif name not in {v.value for v in MetaFieldName}:
                txt = self._serialize_custom_value(tag=name, value=field_val, params=params)
            return txt
        return None


def _append_picture_body_children(
    *,
    item: PictureItem,
    doc_serializer: BaseDocSerializer,
    doc: DoclingDocument,
    picture_body_parts: list[str],
    **kwargs: Any,
) -> None:
    """Serialize ``PictureItem`` children into the picture body (after the preamble)."""
    visited: set[str] = kwargs.get("visited") or set()
    visited.add(item.self_ref)
    caption_refs = {c.cref for c in item.captions}
    footnote_refs = {f.cref for f in item.footnotes}
    for child_ref in item.children:
        if child_ref.cref in caption_refs or child_ref.cref in footnote_refs:
            continue
        if child_ref.cref in doc_serializer.get_excluded_refs(**kwargs):
            continue
        child_res = doc_serializer.serialize(
            item=child_ref.resolve(doc),
            **{**kwargs, "visited": visited},
        )
        if child_res.text:
            picture_body_parts.append(child_res.text)


class DocLangPictureSerializer(BasePictureSerializer):
    """DocLang-specific picture item serializer."""

    def _picture_is_chart(self, item: PictureItem) -> bool:
        """Check if predicted class indicates a chart."""
        if item.meta and item.meta.classification:
            return item.meta.classification.get_main_prediction().class_name in {
                PictureClassificationLabel.PIE_CHART.value,
                PictureClassificationLabel.BAR_CHART.value,
                PictureClassificationLabel.STACKED_BAR_CHART.value,
                PictureClassificationLabel.LINE_CHART.value,
                PictureClassificationLabel.FLOW_CHART.value,
                PictureClassificationLabel.SCATTER_CHART.value,
                PictureClassificationLabel.HEATMAP.value,
            }
        return False

    def _picture_is_chem(self, item: PictureItem) -> bool:
        """Check if predicted class indicates a chemistry structure."""
        if item.meta and item.meta.molecule:
            return True
        return False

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
        params = DocLangParams(**kwargs)
        res_parts: list[SerializationResult] = [create_ser_result(span_source=item)]

        if item.self_ref in doc_serializer.get_excluded_refs(**kwargs):
            return create_ser_result()

        caption_head = _serialize_floating_caption_head(
            item=item, doc_serializer=doc_serializer, doc=doc, params=params, **kwargs
        )
        if caption_head:
            res_parts.append(create_ser_result(text=caption_head))

        picture_body_parts: list[str] = []
        tabular_body = ""
        is_chart = self._picture_is_chart(item)
        is_chem = self._picture_is_chem(item)
        has_picture_ct = ContentType.PICTURE in params.content_types
        specific_match = (is_chart and ContentType.CHART in params.content_types) or (
            is_chem and ContentType.CHEMISTRY in params.content_types
        )
        any_match = has_picture_ct or specific_match

        picture_label = _element_label_for_serialization(
            raw_label=_picture_classification_label_value(item),
            params=params,
        )
        custom_head = ""
        if any_match and item.meta:
            meta_kwargs = dict(**kwargs)
            blocked = set(params.blocked_meta_names) | {MetaFieldName.CLASSIFICATION}
            if not specific_match:
                blocked |= {MetaFieldName.MOLECULE, MetaFieldName.TABULAR_CHART}
            meta_kwargs["blocked_meta_names"] = blocked
            meta_res = doc_serializer.serialize_meta(item=item, **meta_kwargs)
            if meta_res.text:
                custom_head = meta_res.text
                res_parts.append(meta_res)

            if specific_match and item.meta and item.meta.tabular_chart:
                chart_data = item.meta.tabular_chart.chart_data
                if chart_data and chart_data.table_cells:
                    temp_doc = DoclingDocument(name="temp")
                    temp_table = temp_doc.add_table(data=chart_data)
                    params_chart = DocLangParams(**{**params.model_dump(), "add_table_cell_location": False})
                    otsl_content = DocLangTableSerializer()._emit_otsl(
                        item=temp_table,  # type: ignore[arg-type]
                        doc_serializer=doc_serializer,
                        doc=temp_doc,
                        params=params_chart,
                        **kwargs,
                    )
                    tabular_body = _wrap(text=otsl_content, wrap_tag=DocLangToken.TABULAR.value)

        uri = _image_src_uri(item=item, doc=doc, params=params)
        # v0.6 picture body: preamble (<src>, <tabular>), then semantic children.
        if uri:
            picture_body_parts.append(_create_src_token(uri=uri))
        if tabular_body:
            picture_body_parts.append(tabular_body)
        _append_picture_body_children(
            item=item,
            doc_serializer=doc_serializer,
            doc=doc,
            picture_body_parts=picture_body_parts,
            **kwargs,
        )

        head = _element_head_prefix(
            item=item,
            doc=doc,
            params=params,
            label_value=picture_label,
            caption_text=caption_head or None,
            custom_text=custom_head or None,
            include_item_meta_head=any_match,
        )
        inner = head + "".join(picture_body_parts)
        picture_open = f"<{DocLangToken.PICTURE.value}"
        if tabular_body:
            picture_open += f' {DocLangAttributeKey.CLASS.value}="chart"'
        picture_open += ">"
        picture_text = f"{picture_open}{inner}</{DocLangToken.PICTURE.value}>"

        before, after = _serialize_floating_satellites(
            item=item, doc_serializer=doc_serializer, doc=doc, params=params, **kwargs
        )
        res_parts.extend(before + after)

        if not inner and not (before or after):
            if params.suppress_empty_elements:
                return create_ser_result()
            text_res = f"<{DocLangToken.PICTURE.value}></{DocLangToken.PICTURE.value}>"
        elif before or after:
            # Wrap the host with its satellites so that they can be re-attached on deserialization.
            text_res = _wrap(
                text="".join(r.text for r in before) + picture_text + "".join(r.text for r in after),
                wrap_tag=DocLangToken.GROUP.value,
            )
        else:
            text_res = picture_text

        return create_ser_result(text=text_res, span_source=res_parts)


def _table_fragment_bounds(item: TableItem, prov_index: int) -> tuple[int, int, int, int]:
    """Return half-open ``(row_start, row_end, col_start, col_end)`` for a prov fragment."""
    nprov = len(item.prov)
    if not item.data:
        return 0, 0, 0, 0
    nrows, ncols = item.data.num_rows, item.data.num_cols
    if nprov <= 1:
        return 0, nrows, 0, ncols
    page_nos = [p.page_no for p in item.prov]
    if len(set(page_nos)) == 1:
        c0 = prov_index * ncols // nprov
        c1 = (prov_index + 1) * ncols // nprov
        return 0, nrows, c0, c1
    r0 = prov_index * nrows // nprov
    r1 = (prov_index + 1) * nrows // nprov
    return r0, r1, 0, ncols


class DocLangTableSerializer(BaseTableSerializer):
    """DocLang-specific table item serializer."""

    # _get_table_token no longer needed; OTSL tokens are emitted via vocabulary

    @staticmethod
    def _otsl_origin_token_for_slice(
        *,
        cell: TableCell,
        row_idx: int,
        col_idx: int,
        rowstart: int,
        colstart: int,
        row_start: int,
        col_start: int,
        has_content: bool,
    ) -> DocLangToken:
        """Pick OTSL origin token for a cell origin inside a table fragment slice."""
        cont_left = col_idx == col_start and col_start > 0
        cont_up = rowstart < row_start and row_idx == row_start
        if cont_left and cont_up:
            return DocLangToken.XCEL
        if cont_up:
            return DocLangToken.UCEL
        if cont_left:
            return DocLangToken.LCEL
        if has_content:
            if cell.column_header and cell.row_header:
                return DocLangToken.CORN
            if cell.column_header:
                return DocLangToken.CHED
            if cell.row_header:
                return DocLangToken.RHED
            if cell.row_section:
                return DocLangToken.SROW
            return DocLangToken.FCEL
        if cell.column_header and cell.row_header:
            return DocLangToken.CORN
        return DocLangToken.ECEL

    def _emit_otsl(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        params: "DocLangParams",
        row_start: int = 0,
        row_end: int | None = None,
        col_start: int = 0,
        col_end: int | None = None,
        **kwargs: Any,
    ) -> str:
        """Emit OTSL payload using DocLang tokens and location semantics.

        Location tokens are included only when all required information is available
        (cell bboxes, provenance, page info, valid page size). Otherwise, location
        tokens are omitted without raising errors.

        Optional ``row_*`` / ``col_*`` bounds restrict output to a table fragment slice
        (for multi-prov threading); continuation tokens (``lcel``/``ucel``/``xcel``)
        are used at slice edges per the DocLang OTSL rules.
        """
        if not item.data or not item.data.table_cells:
            return ""

        nrows, ncols = item.data.num_rows, item.data.num_cols
        row_end = nrows if row_end is None else row_end
        col_end = ncols if col_end is None else col_end

        # Determine if we need page context for location serialization
        # Only proceed if all required information is available
        need_cell_loc = False
        page_no = 0
        page_w, page_h = (1.0, 1.0)

        if params.add_table_cell_location:
            # Check if we have all required information for location serialization
            if item.prov and len(item.prov) > 0:
                page_no = item.prov[0].page_no
                if doc.pages and page_no in doc.pages:
                    page_w, page_h = doc.pages[page_no].size.as_tuple()
                    if page_w > 0 and page_h > 0:
                        # All prerequisites met, enable location serialization
                        # Individual cells will still be checked for bbox availability
                        need_cell_loc = True

        parts: list[str] = []
        grid = item.data.grid  # computed on every access, so build it only once
        for i in range(row_start, row_end):
            for j in range(col_start, col_end):
                cell = grid[i][j]

                rowstart = cell.start_row_offset_idx
                colstart = cell.start_col_offset_idx

                if rowstart != i or colstart != j:
                    # Continuation slot of a spanning cell: its content was emitted at the origin slot.
                    # Rendering it again here would repeat the work (and the nested rich content) per slot.
                    if rowstart != i and colstart != j:
                        parts.append(DocLangVocabulary._create_selfclosing_token(token=DocLangToken.XCEL))
                    elif rowstart != i:
                        parts.append(DocLangVocabulary._create_selfclosing_token(token=DocLangToken.UCEL))
                    else:
                        parts.append(DocLangVocabulary._create_selfclosing_token(token=DocLangToken.LCEL))
                    continue

                content = cell._get_text(doc=doc, doc_serializer=doc_serializer, **kwargs).strip()

                # Optional per-cell location
                cell_loc = ""
                if need_cell_loc and cell.bbox is not None:
                    bbox = cell.bbox.to_top_left_origin(page_h).as_tuple()
                    cell_loc = _create_location_tokens_for_bbox(
                        bbox=bbox,
                        page_w=page_w,
                        page_h=page_h,
                        xres=params.xsize,
                        yres=params.ysize,
                    )

                origin = self._otsl_origin_token_for_slice(
                    cell=cell,
                    row_idx=i,
                    col_idx=j,
                    rowstart=rowstart,
                    colstart=colstart,
                    row_start=row_start,
                    col_start=col_start,
                    has_content=bool(content),
                )
                parts.append(DocLangVocabulary._create_selfclosing_token(token=origin))
                if content and origin != DocLangToken.ECEL:
                    if cell_loc:
                        parts.append(cell_loc)
                    if ContentType.TABLE_CELL in params.content_types:
                        if not isinstance(cell, RichTableCell):
                            content = doc_serializer.post_process(text=_escape_text(content, params), **kwargs)
                            if not params.use_virtual_text:
                                content = _wrap(text=content, wrap_tag=DocLangToken.TEXT.value)
                        parts.append(content)

            parts.append(DocLangVocabulary._create_selfclosing_token(token=DocLangToken.NL))

        return "".join(parts)

    def _serialize_single_table(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        params: DocLangParams,
        visited: set[str] | None = None,
        thread_id: str | None = None,
        include_caption_head: bool = True,
        row_start: int = 0,
        row_end: int | None = None,
        col_start: int = 0,
        col_end: int | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize one table fragment (single provenance span)."""
        from docling_core.types.doc.labels import DocItemLabel

        res_parts: list[SerializationResult] = []

        caption_head = ""
        if include_caption_head:
            caption_head = _serialize_floating_caption_head(
                item=item, doc_serializer=doc_serializer, doc=doc, params=params, **kwargs
            )
            if caption_head:
                res_parts.append(create_ser_result(text=caption_head))

        host_token = DocLangToken.INDEX if item.label == DocItemLabel.DOCUMENT_INDEX else DocLangToken.TABLE
        inner_parts: list[str] = []
        if ContentType.TABLE in params.content_types:
            otsl_text = self._emit_otsl(
                item=item,
                doc_serializer=doc_serializer,
                doc=doc,
                params=params,
                row_start=row_start,
                row_end=row_end,
                col_start=col_start,
                col_end=col_end,
                visited=visited,
                **kwargs,
            )
            if otsl_text:
                inner_parts.append(otsl_text)

        head = _element_head_prefix(
            item=item,
            doc=doc,
            params=params,
            caption_text=caption_head or None,
            thread_id=thread_id,
        )
        table_text = _wrap(text=head + "".join(inner_parts), wrap_tag=host_token.value)
        res_parts.append(create_ser_result(text=head + "".join(inner_parts), span_source=item))

        before: list[SerializationResult] = []
        after: list[SerializationResult] = []
        if include_caption_head:
            before, after = _serialize_floating_satellites(
                item=item, doc_serializer=doc_serializer, doc=doc, params=params, **kwargs
            )
            res_parts.extend(before + after)

        if not (head or inner_parts) and not (before or after):
            if params.suppress_empty_elements:
                return create_ser_result()
            text_res = f"<{host_token.value}></{host_token.value}>"
        elif before or after:
            # Wrap the host with its satellites so that they can be re-attached on deserialization.
            text_res = _wrap(
                text="".join(r.text for r in before) + table_text + "".join(r.text for r in after),
                wrap_tag=DocLangToken.GROUP.value,
            )
        else:
            text_res = table_text

        return create_ser_result(text=text_res, span_source=res_parts)

    @override
    def serialize(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        params = DocLangParams(**kwargs)

        if item.self_ref in doc_serializer.get_excluded_refs(**kwargs):
            return create_ser_result()

        if len(item.prov) > 1:
            thread_id = _allocate_thread_id(doc_serializer, item)
            res: list[SerializationResult] = []
            for idp, prov_ in enumerate(item.prov):
                row_start, row_end, col_start, col_end = _table_fragment_bounds(item, idp)
                item_ = copy.deepcopy(item)
                item_.prov = [prov_]
                tres = self._serialize_single_table(
                    item=item_,
                    doc_serializer=doc_serializer,
                    doc=doc,
                    params=params,
                    visited=visited,
                    thread_id=thread_id,
                    include_caption_head=idp == 0,
                    row_start=row_start,
                    row_end=row_end,
                    col_start=col_start,
                    col_end=col_end,
                    **kwargs,
                )
                res.append(tres)

            out_parts: list[str] = []
            for idp, tres in enumerate(res):
                if idp > 0 and params.add_page_break and item.prov[idp - 1].page_no != item.prov[idp].page_no:
                    pb = _PageBreakNode(
                        self_ref=f"#/pb/{idp}",
                        prev_page=item.prov[idp - 1].page_no,
                        next_page=item.prov[idp].page_no,
                    )
                    _suppress_document_page_break(
                        doc_serializer,
                        prev_page=item.prov[idp - 1].page_no,
                        next_page=item.prov[idp].page_no,
                    )
                    out_parts.append(_create_page_break_markup(pb))
                out_parts.append(tres.text)
            return create_ser_result(text="".join(out_parts), span_source=res)

        return self._serialize_single_table(
            item=item,
            doc_serializer=doc_serializer,
            doc=doc,
            params=params,
            visited=visited,
            **kwargs,
        )


class DocLangInlineSerializer(BaseInlineSerializer):
    """Inline serializer emitting DocLang `<inline>` and `<location>` tokens."""

    @override
    def serialize(
        self,
        *,
        item: InlineGroup,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        list_level: int = 0,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize inline content with optional location into DocLang."""
        my_visited = visited if visited is not None else set()
        params = DocLangParams(**kwargs)
        parts: list[SerializationResult] = []
        parent_item = item.parent.resolve(doc) if item.parent else None
        if parent_item is None:
            should_wrap = True
        elif isinstance(parent_item, ListItem):
            should_wrap = not params.use_virtual_text or _list_item_has_segment_siblings(item=parent_item, doc=doc)
        elif isinstance(parent_item, TextItem):
            # The text serializer nests only the first child group in the parent item. A later
            # group has no host element and needs its own <text> wrapper, unless the parent has
            # no text and a non-group first child: then all children are already nested.
            first_ref = parent_item.children[0]
            should_wrap = first_ref.cref != item.self_ref and (
                bool(parent_item.text) or isinstance(first_ref.resolve(doc), InlineGroup)
            )
        else:
            should_wrap = True
        # A link shared by all runs moves to the <text> wrapper (see _shared_href).
        if should_wrap and (href_uri := _shared_href(group=item, doc=doc)):
            parts.append(create_ser_result(text=_create_href_token(uri=href_uri)))
        # The runs emit no layer of their own, so the <text> wrapper carries the group's.
        if should_wrap and (layer_token := _create_layer_token(item=item, params=params)):
            parts.append(create_ser_result(text=layer_token))
        if params.add_location:
            # Check if parent is ListItem with provenance - use that instead of children
            parent_item = item.parent.resolve(doc) if item.parent else None
            if isinstance(parent_item, ListItem) and parent_item.prov:
                # Use parent ListItem's provenance
                for prov in parent_item.prov:
                    page_w, page_h = doc.pages[prov.page_no].size.as_tuple()
                    bbox = prov.bbox.to_top_left_origin(page_h).as_tuple()
                    loc_str = _create_location_tokens_for_bbox(
                        bbox=bbox,
                        page_w=page_w,
                        page_h=page_h,
                        xres=params.xsize,
                        yres=params.ysize,
                    )
                    parts.append(create_ser_result(text=loc_str))
            else:
                # Create a single enclosing bbox over inline children
                boxes: list[tuple[float, float, float, float]] = []
                prov_page_w_h: tuple[float, float, int] | None = None
                for it, _ in doc.iterate_items(root=item):
                    if isinstance(it, DocItem) and it.prov:
                        for prov in it.prov:
                            page_w, page_h = doc.pages[prov.page_no].size.as_tuple()
                            boxes.append(prov.bbox.to_top_left_origin(page_h).as_tuple())
                            prov_page_w_h = (page_w, page_h, prov.page_no)
                if boxes and prov_page_w_h is not None:
                    x0 = min(b[0] for b in boxes)
                    y0 = min(b[1] for b in boxes)
                    x1 = max(b[2] for b in boxes)
                    y1 = max(b[3] for b in boxes)
                    page_w, page_h, _ = prov_page_w_h
                    loc_str = _create_location_tokens_for_bbox(
                        bbox=(x0, y0, x1, y1),
                        page_w=page_w,
                        page_h=page_h,
                        xres=params.xsize,
                        yres=params.ysize,
                    )
                    parts.append(create_ser_result(text=loc_str))
        head_parts = list(parts)
        # Runs nested in a group read as part of its flow: only a head needs an element of its own.
        if isinstance(parent_item, InlineGroup):
            should_wrap = bool(head_parts)
        inline_parts = doc_serializer.get_parts(
            item=item,
            list_level=list_level,
            is_inline_scope=True,
            visited=my_visited,
            **{**kwargs, **params.model_dump()},
        )
        parts.extend(inline_parts)
        # Inline runs carry their own significant whitespace; concatenate them faithfully.
        # No delimiter here: a line break reads as a space, `_pretty_print` lays out the element,
        # and `<content>` is the whitespace channel (see `_escape_text`).
        segments = [p.text for p in head_parts if p.text]
        if inline_text := "".join([p.text for p in inline_parts if p.text]):
            segments.append(inline_text)
        text_res = "".join(segments)

        if should_wrap:
            # if "unwrapped", wrap in <text>...</text>
            if text_res or not params.suppress_empty_elements:
                text_res = _wrap(text=text_res, wrap_tag=DocLangToken.TEXT.value)
        return create_ser_result(text=text_res, span_source=parts)


def _track_source(item: NodeItem) -> TrackSource | None:
    """Return the track source of a cue item, timed or not, if it has one."""
    if isinstance(item, DocItem):
        return next((source for source in item.source if isinstance(source, TrackSource)), None)
    return None


def _group_track_source(item: GroupItem, doc: DoclingDocument) -> TrackSource | None:
    """Return the track source of a group: the first one of its members, in document order.

    A group has no source of its own: the members of a group in a turn (e.g. the items of a
    list) each carry the source of the turn. Members with another source are reported by
    ``_warn_track_source_conflicts``.
    """
    for ref in item.children:
        member = ref.resolve(doc)
        source = _group_track_source(member, doc) if isinstance(member, GroupItem) else _track_source(member)
        if source is not None:
            return source
    return None


def _shared_run_source(item: InlineGroup, doc: DoclingDocument) -> TrackSource | None:
    """Return the track source that all runs of inline runs share, if they do."""
    sources = [_track_source(ref.resolve(doc)) for ref in item.children]
    first = sources[0] if sources else None
    return first if first is not None and all(source == first for source in sources) else None


def _warn_track_source_conflicts(item: NodeItem, source: TrackSource, doc: DoclingDocument) -> None:
    """Warn about the items of a cue that DocLang cannot write with their own track source.

    In DocLang, the times and voice of a turn apply to all of its content. An item of the cue
    with another track source, or with several, is written with the source of the turn. The
    cues of a nested track have times of their own.
    """
    conflicts: list[str] = []

    def check(node: NodeItem) -> None:
        if isinstance(node, DocItem):
            track_sources = [s for s in node.source if isinstance(s, TrackSource)]
            if len(track_sources) > 1 or any(s != source for s in track_sources):
                conflicts.append(node.self_ref)
        if not isinstance(node, TrackItem):
            for ref in node.children:
                check(ref.resolve(doc))

    check(item)
    if conflicts:
        warnings.warn(
            f"{', '.join(conflicts)} in the cue {item.self_ref} have another or several track sources, "
            "which DocLang cannot write: they are written with the source of the turn",
            stacklevel=3,
        )


def _create_timestamp_tokens(*, msecs: int) -> str:
    """Write a time offset as a DocLang timestamp run: ``<seconds>`` plus the other non-zero units."""
    hours, rest = divmod(msecs, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, millis = divmod(rest, 1000)
    return "".join(
        DocLangVocabulary._create_selfclosing_token(token=token, attrs={DocLangAttributeKey.VALUE: value})
        for token, value in (
            (DocLangToken.HOURS, hours),
            (DocLangToken.MINUTES, minutes),
            (DocLangToken.SECONDS, seconds),
            (DocLangToken.MSECS, millis),
        )
        if value or token == DocLangToken.SECONDS
    )


@dataclass
class _TrackCue:
    """A cue of a track: the text of a turn, an item of a turn, or a frame."""

    source: TrackSource
    item: NodeItem | None = None  # the cue item; None for a turn split out of inline runs
    text: str | None = None  # a plain text, that a turn of its own writes as a virtual <text>
    frame: bool = False

    @property
    def times(self) -> tuple[int, int] | None:
        """The start and end time in milliseconds, or None for a cue without timing."""
        start, end = self.source.start_time, self.source.end_time
        if start is None or end is None:
            return None
        return round(start * 1000), round(end * 1000)


@dataclass
class _TrackCueBlock:
    """Consecutive cues of a track with the same times, or a turn without timing."""

    start: int | None
    end: int | None
    frame: PictureItem | None = None
    cues: list[_TrackCue] = field(default_factory=list)


def _is_plain_text(item: NodeItem) -> bool:
    """Whether an item is a plain text, which a turn can hold as a virtual ``<text>``."""
    return type(item) is TextItem and item.label == DocItemLabel.TEXT


def _inline_runs_text(item: TextItem, doc: DoclingDocument) -> str:
    """Return the text of a text, or of its inline group child when its own text is empty (a formatted turn)."""
    return item.text or "".join(
        run.text
        for ref in item.children
        if isinstance(group := ref.resolve(doc), InlineGroup)
        for run_ref in group.children
        if isinstance(run := run_ref.resolve(doc), TextItem)
    )


def _track_cues(item: NodeItem, doc: DoclingDocument) -> list[_TrackCue] | None:
    """Return the cues of a child of a track, or None if it is not a cue.

    A cue is an item with a track source, timed or not, or a group whose members have one.
    A timed picture without a voice is a frame. Inline runs with different track sources
    are split into turns of their text, where time or voice changes; formatting is not kept.
    """
    if isinstance(item, InlineGroup):
        if source := _shared_run_source(item, doc):
            return [_TrackCue(source=source, item=item)]
        runs = [ref.resolve(doc) for ref in item.children]
        if not runs or not all(isinstance(run, TextItem) and _track_source(run) for run in runs):
            return None
        cues: list[_TrackCue] = []
        for run in runs:
            source = cast(TrackSource, _track_source(run))
            if cues and cues[-1].source == source:
                cues[-1].text = cast(str, cues[-1].text) + cast(TextItem, run).text
            else:
                cues.append(_TrackCue(source=source, text=cast(TextItem, run).text))
        return cues
    if isinstance(item, GroupItem):
        return [_TrackCue(source=source, item=item)] if (source := _group_track_source(item, doc)) else None
    if (source := _track_source(item)) is None:
        return None
    if isinstance(item, PictureItem) and source.start_time is not None and source.voice is None:
        return [_TrackCue(source=source, item=item, frame=True)]
    if _is_plain_text(item):
        return [_TrackCue(source=source, item=item, text=_inline_runs_text(cast(TextItem, item), doc))]
    return [_TrackCue(source=source, item=item)]


def _is_loose_cue(item: NodeItem, doc: DoclingDocument) -> bool:
    """Whether an item outside a track is a cue of an implicit track.

    That is a text or a picture with a track source, timed or not, or inline runs that all have one.
    """
    if isinstance(item, InlineGroup):
        runs = [ref.resolve(doc) for ref in item.children]
        return bool(runs) and all(isinstance(run, TextItem) and _track_source(run) for run in runs)
    return isinstance(item, TextItem | PictureItem) and _track_source(item) is not None


def _track_cue_blocks(cues: list[_TrackCue]) -> list[_TrackCueBlock]:
    """Group cues into cue blocks, in document order.

    Consecutive cues with the same start and end time share a block. A frame is the still at
    its start time: it joins the block before it if that starts then and has no frame yet,
    else it starts a block. Without timing, a block holds the consecutive cues of one source.
    """
    blocks: list[_TrackCueBlock] = []
    for cue in cues:
        last = blocks[-1] if blocks else None
        times = cue.times
        if cue.frame and times is not None:
            if last is not None and last.start == times[0] and last.frame is None:
                last.frame = cast(PictureItem, cue.item)
            else:
                blocks.append(_TrackCueBlock(start=times[0], end=times[0], frame=cast(PictureItem, cue.item)))
        elif times is None:
            if last is None or last.start is not None or not last.cues or last.cues[-1].source != cue.source:
                blocks.append(_TrackCueBlock(start=None, end=None))
            blocks[-1].cues.append(cue)
        else:
            if last is not None and last.start == times[0] and last.frame is not None and not last.cues:
                last.end = times[1]  # the turns of a block that a frame started
            elif last is None or (last.start, last.end) != times:
                blocks.append(_TrackCueBlock(start=times[0], end=times[1]))
            blocks[-1].cues.append(cue)
    return blocks


def _track_block_turns(block: _TrackCueBlock) -> list[list[_TrackCue]]:
    """Split the cues of a block into turns.

    Consecutive cues with the same source form one turn of semantic elements, unless they are all
    plain texts: then each is a turn of its own, as a virtual ``<text>``.
    """
    runs: list[list[_TrackCue]] = []
    for cue in block.cues:
        if runs and runs[-1][0].source == cue.source:
            runs[-1].append(cue)
        else:
            runs.append([cue])
    turns: list[list[_TrackCue]] = []
    for run in runs:
        if all(cue.text is not None for cue in run):
            turns.extend([cue] for cue in run)
        else:
            turns.append(run)
    return turns


def _serialize_track_cues(
    *,
    items: list[NodeItem],
    owner: str,
    doc_serializer: BaseDocSerializer,
    doc: DoclingDocument,
    params: DocLangParams,
    **kwargs: Any,
) -> str:
    """Serialize the cues of a track as cue blocks, in document order."""
    excluded = doc_serializer.get_excluded_refs(**kwargs)
    visited: set[str] = kwargs.get("visited") or set()
    cues: list[_TrackCue] = []
    add_text = ContentType.TEXT_OTHER in params.content_types
    for item in items:
        if item.self_ref in excluded:
            continue
        # the track writes its cues itself: the document walk must not write them again
        visited.update(
            node.self_ref
            for node, _ in doc.iterate_items(
                root=item, with_groups=True, traverse_pictures=True, included_content_layers=set(ContentLayer)
            )
        )
        item_cues = _track_cues(item, doc)
        if item_cues is None:
            warnings.warn(
                f"{item.self_ref} in track {owner} is not an item with a track source, so it is not serialized",
                stacklevel=2,
            )
            continue
        for cue in item_cues:
            if cue.item is not None:
                _warn_track_source_conflicts(cue.item, cue.source, doc)
        # without text, a turn and its voice are left out
        cues.extend(cue for cue in item_cues if add_text or cue.text is None)

    item_kwargs = {key: value for key, value in kwargs.items() if key != "visited"}
    body: list[str] = []
    for block in _track_cue_blocks(cues):
        body.append(DocLangVocabulary._create_selfclosing_token(token=DocLangToken.BDIV))
        if block.start is not None:
            body.append(_create_timestamp_tokens(msecs=block.start))
            if block.end is not None and block.end > block.start:
                body.append(_create_timestamp_tokens(msecs=block.end))
        if block.frame is not None:
            frame_caption = _serialize_floating_caption_head(
                item=block.frame, doc_serializer=doc_serializer, doc=doc, params=params, **kwargs
            )
            frame_parts = [_element_head_prefix(item=block.frame, doc=doc, params=params, caption_text=frame_caption)]
            if frame_uri := _image_src_uri(item=block.frame, doc=doc, params=params):
                frame_parts.append(_create_src_token(uri=frame_uri))
            body.append(_wrap(text="".join(frame_parts), wrap_tag=DocLangToken.FRAME.value))
        for index, turn in enumerate(_track_block_turns(block)):
            if voice := turn[0].source.voice:
                body.append(_wrap(text=_escape_text(voice, params), wrap_tag=DocLangToken.VOICE.value))
            elif index > 0:
                # an empty voice ends the previous turn
                body.append(_wrap(text="", wrap_tag=DocLangToken.VOICE.value))
            if len(turn) == 1 and (text := turn[0].text) is not None:
                # a virtual <text>, with the element head of its item
                if isinstance(head_item := turn[0].item, DocItem):
                    body.append(_element_head_prefix(item=head_item, doc=doc, params=params, include_layer=False))
                body.append(_escape_text(text, params))
                continue
            for cue in turn:
                if cue.item is None:
                    body.append(_wrap(text=_escape_text(cast(str, cue.text), params), wrap_tag=DocLangToken.TEXT.value))
                else:
                    # the walk of the document skips the cues: serialize each with a walk of its own
                    with _walking_track_cue(doc_serializer):
                        body.append(doc_serializer.serialize(item=cue.item, visited=set(), **item_kwargs).text)
    return "".join(body)


def _serialize_track(
    *,
    item: TrackItem,
    doc_serializer: BaseDocSerializer,
    doc: DoclingDocument,
    **kwargs: Any,
) -> SerializationResult:
    """Serialize a track as ``<track>``: element head, ``<cover>``, then its cue blocks.

    The cues are the children with a ``TrackSource``, timed or not, or groups whose members
    have one (see ``_track_cues``), in document order. A plain text is a turn of
    its own, written as a virtual ``<text>``; consecutive cues with the same source that
    are not all plain texts are one turn of semantic elements. A turn follows a ``<voice>``
    when its source has one. A timed picture without a voice is the ``<frame>`` of its cue
    block. A cue without timing is in a cue block without times.
    """
    params = DocLangParams(**kwargs)
    excluded = doc_serializer.get_excluded_refs(**kwargs)
    if item.self_ref in excluded:
        return create_ser_result()

    _claim_track(doc_serializer, item.self_ref)
    caption_head = _serialize_floating_caption_head(
        item=item, doc_serializer=doc_serializer, doc=doc, params=params, **kwargs
    )
    head = _element_head_prefix(item=item, doc=doc, params=params, caption_text=caption_head or None)
    cover = ""
    if cover_uri := _image_src_uri(item=item, doc=doc, params=params):
        cover = _wrap(text=_create_src_token(uri=cover_uri), wrap_tag=DocLangToken.COVER.value)
    caption_refs = {ref.cref for ref in item.captions}
    cues = _serialize_track_cues(
        items=[child for ref in item.children if (child := ref.resolve(doc)).self_ref not in caption_refs],
        owner=item.self_ref,
        doc_serializer=doc_serializer,
        doc=doc,
        params=params,
        **kwargs,
    )
    inner = head + cover + cues
    if not inner and params.suppress_empty_elements:
        _release_track(doc_serializer, item.self_ref)
        return create_ser_result()
    return create_ser_result(text=_wrap(text=inner, wrap_tag=DocLangToken.TRACK.value), span_source=item)


def _claim_track(doc_serializer: BaseDocSerializer, key: str) -> None:
    """Record a ``<track>`` in document order, before its content may add nested ones."""
    if isinstance(doc_serializer, DocLangDocSerializer) and key not in doc_serializer._track_order:
        doc_serializer._track_order.append(key)


def _release_track(doc_serializer: BaseDocSerializer, key: str) -> None:
    """Forget a ``<track>`` that turned out empty and is not written."""
    if isinstance(doc_serializer, DocLangDocSerializer) and key in doc_serializer._track_order:
        doc_serializer._track_order.remove(key)


@contextmanager
def _walking_track_cue(doc_serializer: BaseDocSerializer) -> Iterator[None]:
    """Mark the walk of the content of a cue of a track, in which no implicit track starts.

    The content of a cue is written by a walk of its own, but it is already a cue: the run of cue
    items it may hold must not be written as a ``<track>`` within the ``<track>``.
    """
    if not isinstance(doc_serializer, DocLangDocSerializer):
        yield
        return
    doc_serializer._track_cue_depth += 1
    try:
        yield
    finally:
        doc_serializer._track_cue_depth -= 1


_IMPLICIT_TRACK = "(implicit)"


def _implicit_track(item: NodeItem, doc: DoclingDocument) -> list[NodeItem]:
    """Return the run of cue sibling items that starts at a cue item outside a ``TrackItem``.

    Consecutive cue items form an implicit track, which any other item ends. A track
    cannot cross an element boundary, so the run stays within the parent of the item.
    The runs of inline runs that are a cue are part of that cue.
    """
    if item.parent is None or not _is_loose_cue(item, doc):
        return []
    parent = item.parent.resolve(doc)
    if isinstance(parent, TrackItem) or _is_loose_cue(parent, doc):
        return []
    siblings = [ref.resolve(doc) for ref in parent.children]
    start = next(i for i, sibling in enumerate(siblings) if sibling.self_ref == item.self_ref)
    run: list[NodeItem] = []
    for sibling in siblings[start:]:
        if not _is_loose_cue(sibling, doc):
            break
        run.append(sibling)
    return run


class DocLangFallbackSerializer(BaseFallbackSerializer):
    """Fallback serializer concatenating text for list/inline groups."""

    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize unsupported nodes by concatenating their textual parts."""
        params = DocLangParams(**kwargs)
        delim = _get_delim(params=DocLangParams(**kwargs))
        if isinstance(item, GroupItem):
            parts = doc_serializer.get_parts(item=item, **kwargs)
            if (
                not params.add_named_groups
                and params.add_page_break
                and isinstance(doc_serializer, DocLangDocSerializer)
            ):
                parts = doc_serializer._order_fragmented_parts_by_page(parts)
            text_res = delim.join([p.text for p in parts if p.text])
            # ListGroup and InlineGroup have their own serializers and never reach
            # the fallback; guard anyway so they can never be double-wrapped.
            if params.add_named_groups and not isinstance(item, (ListGroup, InlineGroup)):
                head = ""
                if item.label and item.label != GroupLabel.UNSPECIFIED:
                    head = _create_label_token(value=item.label.value)
                text_res = (
                    f"{DocLangVocabulary._create_group_token(name=item.name)}"
                    f"{head}{text_res}"
                    f"{DocLangVocabulary._create_group_token(closing=True)}"
                )
            return create_ser_result(text=text_res, span_source=parts)
        elif isinstance(item, FieldRegionItem | FieldItem):
            parts = []
            is_fri = isinstance(item, FieldRegionItem)
            # Element head (layer, location) for field regions only
            if is_fri and (head := _element_head_prefix(item=item, doc=doc, params=params)):
                parts.append(create_ser_result(text=head, span_source=item))
            parts.extend(doc_serializer.get_parts(item=item, **kwargs))
            text_res = delim.join([p.text for p in parts if p.text])
            tok = DocLangToken.FIELD_REGION if is_fri else DocLangToken.FIELD_ITEM
            text_res = _wrap(text=text_res, wrap_tag=tok.value)
            if isinstance(item, FieldItem):
                text_res = _wrap_in_field_region_if_needed(text=text_res, item=item, doc=doc)
            return create_ser_result(text=text_res, span_source=parts)
        elif isinstance(item, TrackItem):
            return _serialize_track(item=item, doc_serializer=doc_serializer, doc=doc, **kwargs)
        return create_ser_result()


class DocLangKeyValueSerializer(BaseKeyValueSerializer):
    """No-op serializer for key/value items in DocLang."""

    @override
    def serialize(
        self,
        *,
        item: KeyValueItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Return an empty result for key/value items."""
        return create_ser_result()


class DocLangFormSerializer(BaseFormSerializer):
    """No-op serializer for form items in DocLang."""

    @override
    def serialize(
        self,
        *,
        item: FormItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Return an empty result for form items."""
        return create_ser_result()


class DocLangAnnotationSerializer(BaseAnnotationSerializer):
    """No-op annotation serializer; DocLang relies on meta instead."""

    @override
    def serialize(
        self,
        *,
        item: DocItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Return an empty result; annotations are handled via meta."""
        return create_ser_result()


class DocLangDocSerializer(DocSerializer):
    """DocLang document serializer."""

    _suppressed_page_breaks: set[tuple[int, int]] = PrivateAttr(default_factory=set)
    _next_thread_id: int = PrivateAttr(default=1)
    _thread_id_by_ref: dict[str, str] = PrivateAttr(default_factory=dict)
    _track_order: list[str] = PrivateAttr(default_factory=list)
    _track_cue_depth: int = PrivateAttr(default=0)
    """Depth of the walks of the content of track cues, in which no implicit track starts."""

    @property
    def track_numbers(self) -> dict[str, int]:
        """The 1-based position of each written ``<track>``, by the ``self_ref`` of its ``TrackItem``.

        Available after ``serialize``. Implicit tracks count, but have no entry.
        """
        return {key: i + 1 for i, key in enumerate(self._track_order) if not key.startswith(_IMPLICIT_TRACK)}

    @cached_property
    def _satellites_of_some_item(self) -> set[str]:
        """DocLang emits both captions and footnotes inside their floating item."""
        return self._captions_of_some_item | self._footnotes_of_some_item

    def allocate_thread_id(self, node: NodeItem) -> str:
        """Return a spec-unique positive ``thread_id`` for a fragmented component."""
        if node.self_ref in self._thread_id_by_ref:
            return self._thread_id_by_ref[node.self_ref]
        thread_id = str(self._next_thread_id)
        self._next_thread_id += 1
        self._thread_id_by_ref[node.self_ref] = thread_id
        return thread_id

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
        """Serialize a node, suppressing redundant page breaks already emitted by list/table threading."""
        if isinstance(item, _PageBreakNode):
            key = (item.prev_page, item.next_page)
            if key in self._suppressed_page_breaks:
                self._suppressed_page_breaks.discard(key)
                return create_ser_result()
        if item is not None and not self._track_cue_depth and (run := _implicit_track(item, self.doc)):
            my_kwargs = {**self.params.model_dump(), **kwargs}
            my_visited = visited if visited is not None else set()
            my_visited.add(item.self_ref)
            track_key = f"{_IMPLICIT_TRACK}{item.self_ref}"
            _claim_track(self, track_key)
            cues = _serialize_track_cues(
                items=run,
                owner="(implicit)",
                doc_serializer=self,
                doc=self.doc,
                params=DocLangParams(**my_kwargs),
                **(my_kwargs | {"visited": my_visited}),
            )
            if not cues:
                _release_track(self, track_key)
                return create_ser_result()
            spans = [
                create_ser_result(span_source=cue)
                for unit in run
                for cue in ([unit] if isinstance(unit, DocItem) else [ref.resolve(self.doc) for ref in unit.children])
                if isinstance(cue, DocItem)
            ]
            return create_ser_result(text=_wrap(text=cues, wrap_tag=DocLangToken.TRACK.value), span_source=spans)
        return super().serialize(
            item=item,
            list_level=list_level,
            is_inline_scope=is_inline_scope,
            visited=visited,
            **kwargs,
        )

    @override
    def serialize_hyperlink(
        self,
        text: str,
        hyperlink: AnyUrl | PurePath,
        **kwargs: Any,
    ) -> str:
        r"""Hyperlinks are emitted as ``<href uri=\"...\"/>`` in element head, not inline."""
        return text

    text_serializer: BaseTextSerializer = DocLangTextSerializer()
    table_serializer: BaseTableSerializer = DocLangTableSerializer()
    picture_serializer: BasePictureSerializer = DocLangPictureSerializer()
    key_value_serializer: BaseKeyValueSerializer = DocLangKeyValueSerializer()
    form_serializer: BaseFormSerializer = DocLangFormSerializer()
    fallback_serializer: BaseFallbackSerializer = DocLangFallbackSerializer()

    list_serializer: BaseListSerializer = DocLangListSerializer()
    inline_serializer: BaseInlineSerializer = DocLangInlineSerializer()

    meta_serializer: BaseMetaSerializer = DocLangMetaSerializer()
    annotation_serializer: BaseAnnotationSerializer = DocLangAnnotationSerializer()

    params: DocLangParams = DocLangParams()

    @override
    def _meta_is_wrapped(self) -> bool:
        return True

    @override
    def serialize_captions(
        self,
        item: FloatingItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's captions with DocLang location tokens."""
        params = DocLangParams(**kwargs)
        results: list[SerializationResult] = []
        for caption in _resolve_satellites(refs=item.captions, doc_serializer=self, doc=self.doc, **kwargs):
            text = _serialize_satellite(
                item=caption,
                tag=DocLangToken.CAPTION,
                content_type=ContentType.REF_CAPTION,
                doc=self.doc,
                params=params,
                doc_serializer=self,
                **kwargs,
            )
            if text:
                results.append(create_ser_result(text=text, span_source=caption))
        return create_ser_result(text="".join(r.text for r in results), span_source=results)

    @override
    def serialize_footnotes(
        self,
        item: FloatingItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's footnotes with DocLang location tokens."""
        params = DocLangParams(**kwargs)
        results: list[SerializationResult] = []
        for ftn in _resolve_satellites(refs=item.footnotes, doc_serializer=self, doc=self.doc, **kwargs):
            text_res = _serialize_satellite(
                item=ftn,
                tag=DocLangToken.FOOTNOTE,
                content_type=ContentType.REF_FOOTNOTE,
                doc=self.doc,
                params=params,
                doc_serializer=self,
                **kwargs,
            )
            if text_res:
                results.append(create_ser_result(text=text_res))

        text_res = "".join([r.text for r in results])

        return create_ser_result(text=text_res, span_source=results)

    def _create_head(self) -> str:
        """Create the head section of the DocLang document."""
        parts = []
        if self.params.xsize != DOCLANG_DFLT_RESOLUTION or self.params.ysize != DOCLANG_DFLT_RESOLUTION:
            parts.append(f'<default_resolution width="{self.params.xsize}" height="{self.params.ysize}"/>')
        return _wrap(text="".join(parts), wrap_tag=DocLangToken.HEAD.value) if parts else ""

    def _is_content_tag(self, tag: str) -> bool:
        return tag in {DocLangToken.CONTENT.value}

    def _remove_content_subtrees(self, element: ET.Element) -> None:
        """Remove any child that is a regarded as content element and its entire subtree."""
        to_remove = []
        for child in element:
            if self._is_content_tag(child.tag):
                to_remove.append(child)
            else:
                self._remove_content_subtrees(child)
        for child in to_remove:
            element.remove(child)

    def _strip_text_from_element(self, element: ET.Element) -> None:
        """Remove all text content and whitespace from element."""
        element.text = None
        for child in element:
            self._strip_text_from_element(child)
            child.tail = None

    def _filter_out_all_content(self, text: str) -> str:
        root = fromstring(text)
        self._remove_content_subtrees(root)
        self._strip_text_from_element(root)
        out = ET.tostring(root, encoding="unicode", method="xml", short_empty_elements=True)
        return out

    def _serializes_all_pages(self) -> bool:
        """Return whether the parameters leave out no page of the document."""
        return (
            self.params.pages is None
            and self.params.start_idx == 0
            and self.params.stop_idx == CommonParams.model_fields["stop_idx"].default
        )

    def _first_content_page(self) -> int | None:
        """Return the page of the first provenance of the first item that has one, if any."""
        for item, _ in self.doc.iterate_items(with_groups=False, included_content_layers=self.params.layers):
            if isinstance(item, DocItem) and item.prov:
                return item.prov[0].page_no
        return None

    def _align_page_breaks(self, text: str) -> str:
        """Replace page-break markers by one ``<page_break/>`` per page declared in the document.

        A transition from page ``prev`` to page ``next`` emits one break for each page
        in ``doc.pages`` in the range ``(prev, next]``, and at least one. When the whole
        document is serialized, the declared pages before the first and after the last
        serialized page are covered as well. The number of breaks is bounded by the
        number of declared pages; page numbers that are not declared do not add breaks.

        Args:
            text: The serialized document body containing page-break markers.

        Returns:
            The text with the markers replaced by ``<page_break/>`` elements.
        """
        page_sep = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.PAGE_BREAK)
        declared_pages = sorted(self.doc.pages)
        breaks = list(self._get_page_breaks(text=text))
        for full_match, prev_page, next_page in breaks:
            skipped = bisect_right(declared_pages, next_page) - bisect_right(declared_pages, prev_page)
            # a transition needs a break even when neither page is declared
            text = text.replace(full_match, page_sep * max(1, skipped))

        if not declared_pages or not self._serializes_all_pages():
            return text
        if breaks:
            first_page = breaks[0][1]
            last_page = max(next_page for _, _, next_page in breaks)
        else:
            content_page = self._first_content_page()
            first_page = last_page = declared_pages[0] if content_page is None else content_page
        leading = page_sep * bisect_left(declared_pages, first_page)
        trailing = page_sep * (len(declared_pages) - bisect_right(declared_pages, last_page))
        return f"{leading}{text}{trailing}"

    def _order_fragmented_parts_by_page(
        self,
        parts: list[SerializationResult],
    ) -> list[SerializationResult]:
        """Regroup internally fragmented results into page-major order."""
        has_internal_page_break = any(
            not isinstance(part, _PageBreakSerResult) and any(self._get_page_breaks(text=part.text)) for part in parts
        )
        if not has_internal_page_break:
            return parts

        page_parts: dict[int, list[SerializationResult]] = {}
        pending_unpaged: list[SerializationResult] = []
        current_page: int | None = None

        def append_to_page(page_no: int, part: SerializationResult) -> None:
            nonlocal pending_unpaged
            bucket = page_parts.setdefault(page_no, [])
            if pending_unpaged:
                bucket.extend(pending_unpaged)
                pending_unpaged = []
            bucket.append(part)

        for part in parts:
            if isinstance(part, _PageBreakSerResult):
                current_page = part.node.next_page
                continue

            page_breaks = list(self._get_page_breaks(text=part.text))
            if page_breaks:
                remainder = part.text
                fragment_page = page_breaks[0][1]
                for marker, _, next_page in page_breaks:
                    fragment_text, separator, remainder = remainder.partition(marker)
                    if not separator:
                        continue
                    if fragment_text:
                        append_to_page(
                            fragment_page,
                            create_ser_result(text=fragment_text, span_source=[part]),
                        )
                    fragment_page = next_page
                if remainder:
                    append_to_page(
                        fragment_page,
                        create_ser_result(text=remainder, span_source=[part]),
                    )
                current_page = fragment_page
                continue

            page_no = next(
                (span.item.prov[0].page_no for span in part.spans if span.item.prov),
                current_page,
            )
            if page_no is None:
                pending_unpaged.append(part)
            else:
                append_to_page(page_no, part)
                current_page = page_no

        if pending_unpaged:
            if current_page is None:
                return pending_unpaged
            page_parts.setdefault(current_page, []).extend(pending_unpaged)

        ordered_parts: list[SerializationResult] = []
        ordered_pages = sorted(page_parts)
        for index, page_no in enumerate(ordered_pages):
            if index:
                prev_page = ordered_pages[index - 1]
                page_break = _PageBreakNode(
                    self_ref=f"#/pb/{index}",
                    prev_page=prev_page,
                    next_page=page_no,
                )
                ordered_parts.append(create_ser_result(text=_create_page_break_markup(page_break)))
            ordered_parts.extend(page_parts[page_no])
        return ordered_parts

    def _serialize_body(self, **kwargs) -> SerializationResult:
        """Serialize the document body."""
        self._suppressed_page_breaks = set()
        self._next_thread_id = 1
        self._thread_id_by_ref = {}

        # intercept from DocLangDocSerializer to update param kwargs:
        my_delta = {}
        if not self.params.add_content:
            # in this case filtering is done by XML-based post-processing
            params = self.params.model_copy(deep=True)
            params.content_types = set(ContentType)
            my_delta = params.model_dump()
        my_kwargs = {**kwargs, **my_delta}
        subparts = self.get_parts(**my_kwargs)
        res = self.serialize_doc(parts=subparts, **my_kwargs)
        return res

    @override
    def serialize_doc(
        self,
        *,
        parts: list[SerializationResult],
        **kwargs: Any,
    ) -> SerializationResult:
        """Doc-level serialization with DocLang root wrapper."""
        # Note: removed internal thread counting; not used.

        delim = _get_delim(params=self.params)

        open_token: str = DocLangVocabulary._create_doclang_root(
            namespace=DOCLANG_NAMESPACE if self.params.include_namespace else None,
            version=_DOCLANG_VERSION if self.params.include_version else None,
        )
        head = self._create_head()
        close_token: str = DocLangVocabulary._create_doclang_root(closing=True)

        if self.params.add_page_break:
            parts = self._order_fragmented_parts_by_page(parts)

        text_res = delim.join([p.text for p in parts if p.text])

        if self.params.add_page_break:
            text_res = self._align_page_breaks(text_res)

        text_res = f"{open_token}{head}{text_res}{close_token}"

        if not self.params.add_content:
            # do XML-based post-filtering
            text_res = self._filter_out_all_content(text_res)

        unwrap_content = self.params.content_wrapping_mode == WrapMode.AUTO
        if unwrap_content or self.params.pretty_indentation is not None:
            try:
                my_root = parseString(text_res).documentElement
            except Exception as e:
                ctx = _xml_error_context(text_res, e)
                raise ValueError(f"XML post-processing failed: {e}\n--- XML context ---\n{ctx}") from e
            if my_root is None:
                raise ValueError("XML post-processing failed: documentElement is None")
            if unwrap_content:
                _unwrap_redundant_content(cast(Element, my_root))
            if self.params.pretty_indentation is None:
                text_res = my_root.toxml()

        if self.params.pretty_indentation is not None:
            text_res = _pretty_print(cast(Element, my_root), self.params.pretty_indentation)

            if self.params.preserve_empty_non_selfclosing:
                # Expand self-closing forms for tokens that are not allowed
                # to be self-closing according to the vocabulary.
                # Example: <ldiv/> -> <ldiv></ldiv>
                non_selfclosing = [tok for tok in DocLangToken if tok not in DocLangVocabulary.IS_SELFCLOSING]

                def _expand_tag(text: str, name: str) -> str:
                    # Match <name/> or <name .../>
                    pattern = rf"<\s*{name}(\s[^>]*)?/\s*>"
                    return re.sub(pattern, rf"<{name}\1></{name}>", text)

                for tok in non_selfclosing:
                    text_res = _expand_tag(text_res, tok.value)

        return create_ser_result(text=text_res, span_source=parts)

    @override
    def requires_page_break(self):
        """Return whether page breaks should be emitted for the document."""
        return self.params.add_page_break

    @override
    def serialize_bold(self, text: str, **kwargs: Any) -> str:
        """Apply DocLang-specific bold serialization."""
        return _wrap(text=text, wrap_tag=DocLangToken.BOLD.value)

    @override
    def serialize_italic(self, text: str, **kwargs: Any) -> str:
        """Apply DocLang-specific italic serialization."""
        return _wrap(text=text, wrap_tag=DocLangToken.ITALIC.value)

    @override
    def serialize_underline(self, text: str, **kwargs: Any) -> str:
        """Apply DocLang-specific underline serialization."""
        return _wrap(text=text, wrap_tag=DocLangToken.UNDERLINE.value)

    @override
    def serialize_strikethrough(self, text: str, **kwargs: Any) -> str:
        """Apply DocLang-specific strikethrough serialization."""
        return _wrap(text=text, wrap_tag=DocLangToken.STRIKETHROUGH.value)

    @override
    def serialize_subscript(self, text: str, **kwargs: Any) -> str:
        """Apply DocLang-specific subscript serialization."""
        return _wrap(text=text, wrap_tag=DocLangToken.SUBSCRIPT.value)

    @override
    def serialize_superscript(self, text: str, **kwargs: Any) -> str:
        """Apply DocLang-specific superscript serialization."""
        return _wrap(text=text, wrap_tag=DocLangToken.SUPERSCRIPT.value)

    def serialize_rtl(self, text: str, **kwargs: Any) -> str:
        """Apply DocLang-specific right-to-left text serialization."""
        return _wrap(text=text, wrap_tag=DocLangToken.RTL.value)

    @override
    def post_process(
        self,
        text: str,
        *,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | PurePath | None = None,
        **kwargs: Any,
    ) -> str:
        """Apply DocLang text post-processing including RTL direction."""
        res = super().post_process(
            text=text,
            formatting=formatting,
            hyperlink=hyperlink,
            **kwargs,
        )
        params = self.params.merge_with_patch(patch=kwargs)
        if params.include_formatting and get_text_direction(_unescape_text(text)) == "rtl":
            res = self.serialize_rtl(text=res, **kwargs)
        return res
