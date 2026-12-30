"""Define classes for DocLang deserialization.

Aligned to the DocLang specification version ``_DOCLANG_VERSION``. In a ``<track>``,
``<chapter>``, per-cue ``<audio>`` and the ``<frame>`` of a cue block without a start time
have no counterpart in ``DoclingDocument`` yet and are skipped with a warning.
"""

import re
import warnings
from collections.abc import Callable, Sequence
from itertools import groupby
from pathlib import Path
from typing import Any, ClassVar, Literal, Optional, cast
from xml.dom.minidom import Element, Node, Text
from xml.sax.saxutils import escape

from defusedxml.minidom import parseString
from PIL import Image as PILImage
from pydantic import AnyUrl, BaseModel, PrivateAttr, ValidationError
from typing_extensions import override

from docling_core.transforms.deserializer.base import BaseDocDeserializer
from docling_core.transforms.deserializer.doclang_source_mapping import (
    DocLangSourceMap,
    DocLangSourceTarget,
    _DocLangSourceRecorder,
)
from docling_core.transforms.serializer._doclang_utils import (
    _DOCLANG_META_TAG_DESCRIPTION,
    _DOCLANG_META_TAG_SMILES,
    _DOCLANG_META_TAG_SUMMARY,
    _ELEMENT_HEAD_TAGS,
    _FORMATTING_TAGS,
    _RAW_TEXT_TAGS,
    _TIMESTAMP_UNIT_MSECS,
    _XML_WHITESPACE,
    DOCLANG_DFLT_RESOLUTION,
    DocLangAttributeKey,
    DocLangAttributeValue,
    DocLangCategory,
    DocLangToken,
    DocLangVocabulary,
    _append_textual_fragment,
    _apply_whitespace_rules,
    _code_language_label_from_doclang,
    _is_virtual_text,
    _is_virtual_text_part,
    _merge_table_data,
    _picture_classification_label_from_doclang,
    _provenance_with_charspan,
    _thread_table_merge_offset,
    _wrap,
    _xml_error_context,
)
from docling_core.types.doc import (
    BaseMeta,
    BoundingBox,
    CodeItem,
    ContentLayer,
    DescriptionMetaField,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    FloatingItem,
    FloatingMeta,
    Formatting,
    FormItem,
    GroupItem,
    InlineGroup,
    KeyValueItem,
    ListGroup,
    ListItem,
    MetaUtils,
    MoleculeMetaField,
    NodeItem,
    PictureClassificationMetaField,
    PictureClassificationPrediction,
    PictureItem,
    PictureMeta,
    ProvenanceItem,
    Script,
    SectionHeaderItem,
    Size,
    SummaryMetaField,
    TableCell,
    TableData,
    TableItem,
    TabularChartMetaField,
    TextItem,
    TrackItem,
    TrackSource,
)
from docling_core.types.doc.base import CoordOrigin
from docling_core.types.doc.document import (
    FieldHeadingItem,
    FieldItem,
    FieldRegionItem,
    FieldValueItem,
    FormulaItem,
    ImageRef,
    RichTableCell,
    TitleItem,
)
from docling_core.types.doc.document import (
    GroupItem as GroupItemType,
)
from docling_core.types.doc.labels import CodeLanguageLabel, GroupLabel
from docling_core.types.doc.utils import _ensure_within_size_limit, resolve_archive_path
from docling_core.utils.settings import settings

__all__ = ["DocLangDocDeserializer", "DocLangSourceMap", "DocLangSourceTarget"]

# Mixed-content hosts preserve their semantic label or, for TEXT, their provenance.
# A bare InlineGroup already serializes as <text>, so TEXT needs a host only when located.
# FORMULA is absent because a formula cannot hold prose runs.
_INLINE_HOST_LABELS: frozenset[DocItemLabel] = frozenset(
    {DocItemLabel.TEXT, DocItemLabel.CAPTION, DocItemLabel.FOOTNOTE, DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}
)


def _utf8_byte_length(text: str) -> int:
    """Return UTF-8 byte length of ``text`` without retaining the encoded buffer."""
    # encode builds a temporary bytes object; acceptable for a one-shot gate check.
    return len(text.encode("utf-8"))


_CDATA_SECTION_RE = re.compile(r"(<!\[CDATA\[.*?\]\]>)", re.DOTALL)
_XML_ILLEGAL_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_BARE_AMP_RE = re.compile(r"&(?!(?:[A-Za-z][\w.-]*|#[0-9]+|#x[0-9A-Fa-f]+);)")
_BARE_LT_RE = re.compile(r"<(?![A-Za-z_:/!?])")


def _repair_unescaped_xml_text(text: str) -> str:
    """Escape characters that can only be text, leaving markup and CDATA untouched.

    Fixes bare ``&``, a ``<`` that cannot start markup, a stray ``]]>``, and drops
    control characters that XML 1.0 forbids. A ``<`` followed by a name character
    is never touched, so no tag structure is guessed.
    """
    parts = _CDATA_SECTION_RE.split(_XML_ILLEGAL_CTRL_RE.sub("", text))
    for i in range(0, len(parts), 2):  # even indices are outside CDATA sections
        part = _BARE_AMP_RE.sub("&amp;", parts[i])
        part = _BARE_LT_RE.sub("&lt;", part)
        parts[i] = part.replace("]]>", "]]&gt;")
    return "".join(parts)


def _enforce_doclang_dom_budgets(
    root: Element,
    *,
    max_depth: int,
    max_elements: int,
) -> None:
    """Reject deeply nested or extremely large DocLang DOMs (iterative walk)."""
    if max_depth <= 0:
        raise ValueError(f"max_doclang_xml_depth must be positive, got {max_depth}")
    if max_elements <= 0:
        raise ValueError(f"max_doclang_xml_elements must be positive, got {max_elements}")

    element_count = 0
    # (node, depth) — depth is 1 for the documentElement
    stack: list[tuple[Element, int]] = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        element_count += 1
        if element_count > max_elements:
            raise ValueError(f"DocLang XML exceeds element count limit of {max_elements}")
        if depth > max_depth:
            raise ValueError(f"DocLang XML exceeds nesting depth limit of {max_depth}")
        for child in node.childNodes:
            if isinstance(child, Element):
                stack.append((child, depth + 1))


class DocLangDocDeserializer(BaseDocDeserializer, BaseModel):
    """DocLang deserializer."""

    # Internal state used while walking the tree (private instance attributes)
    _page_no: int = PrivateAttr(default=1)
    _default_resolution: int = PrivateAttr(default=DOCLANG_DFLT_RESOLUTION)
    _default_page_width: int = PrivateAttr(default=DOCLANG_DFLT_RESOLUTION)
    _default_page_height: int = PrivateAttr(default=DOCLANG_DFLT_RESOLUTION)
    _thread_registry: dict[tuple[str, str], NodeItem] = PrivateAttr(default_factory=dict)
    _media_root: Path | None = PrivateAttr(default=None)
    _max_xml_bytes: int = PrivateAttr(default=settings.max_doclang_xml_bytes)
    _max_xml_depth: int = PrivateAttr(default=settings.max_doclang_xml_depth)
    _max_xml_elements: int = PrivateAttr(default=settings.max_doclang_xml_elements)
    # Optional sidecar: deserialization output must not depend on recorded bindings.
    _source_recorder: _DocLangSourceRecorder = PrivateAttr(default_factory=_DocLangSourceRecorder)

    def _thread_registry_key(self, *, thread_id: str, host: str) -> tuple[str, str]:
        return (thread_id, host)

    def _parse_xml_string(self, text: str) -> Element:
        """Parse DocLang (or fragment) XML under configured size/depth/element budgets."""
        if self._max_xml_bytes <= 0:
            raise ValueError(f"max_doclang_xml_bytes must be positive, got {self._max_xml_bytes}")
        nbytes = _utf8_byte_length(text)
        if nbytes > self._max_xml_bytes:
            raise ValueError(f"DocLang XML exceeds size limit of {self._max_xml_bytes} bytes")

        try:
            root_node = parseString(text).documentElement
        except Exception as e:
            ctx = _xml_error_context(text, e)
            raise ValueError(f"Invalid DocLang XML: {e}\n--- XML context ---\n{ctx}") from e
        if root_node is None:
            raise ValueError("Invalid DocLang XML: missing documentElement")
        root = cast(Element, root_node)
        _enforce_doclang_dom_budgets(
            root,
            max_depth=self._max_xml_depth,
            max_elements=self._max_xml_elements,
        )
        return root

    @override
    def deserialize_str(self, text: str, **kwargs: Any) -> DoclingDocument:
        """Deserialize DocLang XML into a DoclingDocument.

        Args:
            text: DocLang XML string to parse.
            page_no: Starting page number (default 1), passed via ``kwargs``.
            media_root: Optional archive root for resolving relative ``<src uri="..."/>``
                paths from a DocLang archive package.
            max_xml_bytes: Optional override for ``settings.max_doclang_xml_bytes``.
            max_xml_depth: Optional override for ``settings.max_doclang_xml_depth``.
            max_xml_elements: Optional override for ``settings.max_doclang_xml_elements``.
            source_map: Optional recorder output populated with XPath-to-semantic bindings.
            repair_unescaped_text: If ``True``, repair unescaped text (bare ``&``, a ``<`` that
                cannot start markup, a stray ``]]>``, illegal control characters) before parsing.
                Tag structure is never altered. Default ``False``: input must be well-formed XML.

        Returns:
            A populated `DoclingDocument` parsed from the input.
        """
        page_no: int = kwargs.get("page_no", 1)
        media_root = kwargs.get("media_root")
        self._media_root = Path(media_root).resolve() if media_root is not None else None
        self._max_xml_bytes = int(kwargs.get("max_xml_bytes", settings.max_doclang_xml_bytes))
        self._max_xml_depth = int(kwargs.get("max_xml_depth", settings.max_doclang_xml_depth))
        self._max_xml_elements = int(kwargs.get("max_xml_elements", settings.max_doclang_xml_elements))
        self._source_recorder = _DocLangSourceRecorder(kwargs.get("source_map"))

        if kwargs.get("repair_unescaped_text", False):
            text = _repair_unescaped_xml_text(text)
        root = self._parse_xml_string(text)
        if root.tagName != DocLangToken.DOCUMENT.value:
            candidates = root.getElementsByTagName(DocLangToken.DOCUMENT.value)
            if candidates:
                root = cast(Element, candidates[0])
        _apply_whitespace_rules(root)

        doc = DoclingDocument(name="Document")
        self._page_no = page_no
        self._default_resolution = DOCLANG_DFLT_RESOLUTION
        self._default_page_width = DOCLANG_DFLT_RESOLUTION
        self._default_page_height = DOCLANG_DFLT_RESOLUTION
        self._apply_default_resolution(root)
        self._thread_registry = {}
        self._ensure_page_exists(doc=doc, page_no=self._page_no)
        self._parse_document_root(doc=doc, root=root)
        return doc

    def _extract_thread_id_from_nodes(self, nodes: Sequence[Node]) -> str | None:
        """Read ``thread_id`` from a ``<thread/>`` element in a node sequence."""
        for node in nodes:
            if isinstance(node, Element) and node.tagName == DocLangToken.THREAD.value:
                thread_id = node.getAttribute(DocLangAttributeKey.THREAD_ID.value)
                if thread_id:
                    return thread_id
        return None

    def _extract_thread_id(self, el: Element) -> str | None:
        """Read ``thread_id`` from an element head."""
        head_nodes, _ = self._split_element_children_head_body(el)
        return self._extract_thread_id_from_nodes(head_nodes)

    def _register_thread(self, *, thread_id: str, host: str, item: NodeItem) -> None:
        self._thread_registry[self._thread_registry_key(thread_id=thread_id, host=host)] = item

    def _get_thread_item(self, thread_id: str, *, host: str) -> NodeItem | None:
        return self._thread_registry.get(self._thread_registry_key(thread_id=thread_id, host=host))

    def _advance_page_break(self, *, doc: DoclingDocument) -> None:
        self._page_no += 1
        self._ensure_page_exists(doc=doc, page_no=self._page_no)

    def _provenance_from_nodes_with_page_breaks(
        self,
        *,
        doc: DoclingDocument,
        nodes: Sequence[Node],
    ) -> list[ProvenanceItem]:
        """Collect provenance quartets, advancing ``_page_no`` at ``<page_break/>``."""
        provs: list[ProvenanceItem] = []
        batch: list[Node] = []
        for node in nodes:
            if isinstance(node, Element) and node.tagName == DocLangToken.PAGE_BREAK.value:
                provs.extend(self._provenance_from_location_nodes(doc=doc, nodes=batch))
                batch = []
                self._advance_page_break(doc=doc)
                self._source_recorder.bind_page(node, self._page_no)
            elif isinstance(node, Element) and node.tagName == DocLangToken.LOCATION.value:
                batch.append(node)
        provs.extend(self._provenance_from_location_nodes(doc=doc, nodes=batch))
        return provs

    def _virtual_text_from_nodes_with_page_breaks(self, nodes: Sequence[Node]) -> str:
        """Extract virtual-text payload, ignoring element-head tokens and page breaks."""
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, Element) and node.tagName == DocLangToken.PAGE_BREAK.value:
                continue
            if isinstance(node, Element) and self._is_element_head_tag(node):
                continue
            if isinstance(node, Text):
                if not node.data.strip(_XML_WHITESPACE):
                    continue
                parts.append(node.data)
            elif isinstance(node, Element) and node.tagName == DocLangToken.CONTENT.value:
                parts.append(self._get_text(node))
        return "".join(parts)

    def _merge_threaded_text_item(
        self,
        *,
        text: str,
        prov_list: list[ProvenanceItem],
        existing: TextItem,
    ) -> TextItem:
        _append_textual_fragment(existing, text=text, prov_list=prov_list)
        return existing

    def _apply_initial_text_provenance(
        self,
        item: TextItem,
        *,
        text: str,
        prov_list: list[ProvenanceItem],
    ) -> None:
        if not prov_list:
            return
        item.prov = _provenance_with_charspan(prov_list[:1], (0, len(text)))
        for prov in prov_list[1:]:
            item.prov.append(prov)

    # ------------- Core walkers -------------
    def _parse_document_root(self, *, doc: DoclingDocument, root: Element) -> None:
        for node in root.childNodes:
            if isinstance(node, Element):
                self._dispatch_element(doc=doc, el=node, parent=None)

    def _dispatch_element(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        name = el.tagName
        if name == DocLangToken.TRACK.value:
            self._parse_track(doc=doc, el=el, parent=parent)
        elif name in {
            DocLangToken.TEXT.value,
            DocLangToken.CAPTION.value,
            DocLangToken.FOOTNOTE.value,
            DocLangToken.PAGE_HEADER.value,
            DocLangToken.PAGE_FOOTER.value,
            DocLangToken.CODE.value,
            DocLangToken.FORMULA.value,
            DocLangToken.LDIV.value,
            DocLangToken.BOLD.value,
            DocLangToken.ITALIC.value,
            DocLangToken.UNDERLINE.value,
            DocLangToken.STRIKETHROUGH.value,
            DocLangToken.SUBSCRIPT.value,
            DocLangToken.SUPERSCRIPT.value,
            DocLangToken.CONTENT.value,
            DocLangToken.HANDWRITING.value,
            DocLangToken.RTL.value,
        }:
            self._parse_text_like(doc=doc, el=el, parent=parent)
        elif name == DocLangToken.PAGE_BREAK.value:
            # Start a new page using the document's declared default resolution
            self._page_no += 1
            self._ensure_page_exists(doc=doc, page_no=self._page_no)
            self._source_recorder.bind_page(el, self._page_no)
        elif name == DocLangToken.HEADING.value:
            self._parse_heading(doc=doc, el=el, parent=parent)
        elif name == DocLangToken.FIELD_HEADING.value:
            self._parse_field_heading(doc=doc, el=el, parent=parent)
        elif name == DocLangToken.FIELD_REGION.value:
            self._parse_field_region(doc=doc, el=el, parent=parent)
        elif name == DocLangToken.FIELD_ITEM.value:
            self._parse_field_item(doc=doc, el=el, parent=parent)
        elif name == DocLangToken.FIELD_KEY.value:
            self._parse_field_key(doc=doc, el=el, parent=parent)
        elif name == DocLangToken.FIELD_VALUE.value:
            self._parse_field_value(doc=doc, el=el, parent=parent)
        elif name == DocLangToken.FIELD_HINT.value:
            self._parse_field_hint(doc=doc, el=el, parent=parent)
        elif name == DocLangToken.CHECKBOX.value:
            self._parse_checkbox(doc=doc, el=el, parent=parent)
        elif name == DocLangToken.LIST.value:
            self._parse_list(doc=doc, el=el, parent=parent)
        elif name == DocLangToken.GROUP.value:
            # A named group is an explicit GroupItem. The float + footnote wrapper
            # never carries a name, so it must be checked first: an article group
            # holding a picture or a table is not a float.
            if group_name := el.getAttribute(DocLangAttributeKey.NAME.value):
                self._parse_named_group(doc=doc, el=el, parent=parent, name=group_name)
            # Float + satellites (extra captions, footnotes): parse as one unit (not a Docling GroupItem).
            elif (host_el := self._float_group_host(el)) is not None:
                if host_el.tagName == DocLangToken.PICTURE.value:
                    self._parse_picture(doc=doc, el=el, parent=parent)
                elif host_el.tagName == DocLangToken.CODE.value:
                    self._parse_code_group(doc=doc, el=el, code_el=host_el, parent=parent)
                else:
                    self._parse_table(doc=doc, el=el, parent=parent)
            else:
                self._walk_children(doc=doc, el=el, parent=parent)
        elif name in {DocLangToken.TABLE.value, DocLangToken.INDEX.value}:
            self._parse_table(doc=doc, el=el, parent=parent)
        elif name == DocLangToken.PICTURE.value:
            self._parse_picture(doc=doc, el=el, parent=parent)
        else:
            self._walk_children(doc=doc, el=el, parent=parent)

    def _parse_named_group(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None, name: str) -> None:
        r"""Rebuild a GroupItem from <group name="..."> and nest its children in it."""
        head_nodes = [node for node in el.childNodes if isinstance(node, Element) and self._is_element_head_tag(node)]
        label = GroupLabel.UNSPECIFIED
        if label_value := self._label_value_from_nodes(head_nodes):
            try:
                label = GroupLabel(label_value)
            except ValueError:
                pass
        group = doc.add_group(label=label, name=name, parent=parent)
        self._source_recorder.bind_item(el, group)
        self._walk_children(doc=doc, el=el, parent=group)

    def _walk_children(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        for node in el.childNodes:
            if isinstance(node, Element):
                # Ignore geometry/meta containers at this level; pass through page breaks
                if node.tagName in {
                    DocLangToken.HEAD.value,
                    DocLangToken.LOCATION.value,
                    DocLangToken.LAYER.value,
                    DocLangToken.LABEL.value,
                    DocLangToken.CUSTOM.value,
                    DocLangToken.CAPTION.value,
                    DocLangToken.SRC.value,
                }:
                    continue
                self._dispatch_element(doc=doc, el=node, parent=parent)

    # ------------- Text blocks -------------

    def _should_preserve_space(self, el: Element) -> bool:
        return el.tagName == DocLangToken.CONTENT.value  # and el.getAttribute("xml:space") == "preserve"

    def _get_children_simple_text_block(self, element: Element) -> str | None:
        result = None
        for el in element.childNodes:
            if isinstance(el, Element):
                if self._is_element_head_tag(el):
                    continue
                if el.tagName not in {
                    DocLangToken.LOCATION.value,
                    DocLangToken.LAYER.value,
                    DocLangToken.LABEL.value,
                    DocLangToken.BR.value,
                    DocLangToken.BOLD.value,
                    DocLangToken.ITALIC.value,
                    DocLangToken.UNDERLINE.value,
                    DocLangToken.STRIKETHROUGH.value,
                    DocLangToken.SUBSCRIPT.value,
                    DocLangToken.SUPERSCRIPT.value,
                    DocLangToken.RTL.value,
                    DocLangToken.HANDWRITING.value,
                    DocLangToken.CONTENT.value,
                }:
                    return None
                elif tmp := self._get_children_simple_text_block(el):
                    if result is not None:
                        return None
                    result = tmp
                elif self._get_text(el):
                    # The child holds text but is itself mixed content.
                    return None
            elif isinstance(el, Text) and el.data.strip(_XML_WHITESPACE):  # TODO should still support whitespace-only
                if result is None:
                    result = (
                        el.data if element.tagName == DocLangToken.CONTENT.value else el.data.strip(_XML_WHITESPACE)
                    )
                else:
                    return None
        return result

    def _is_empty_text_block(self, element: Element) -> bool:
        """Return True when ``element`` has no text and no children other than element-head metadata tags."""
        for node in element.childNodes:
            if isinstance(node, Element):
                if not self._is_element_head_tag(node):
                    return False
            elif isinstance(node, Text) and node.data.strip(_XML_WHITESPACE):
                return False
        return True

    def _is_empty_item(self, element: Element, *, thread_id: str | None) -> bool:
        """Return True when ``element`` is an unthreaded item without any content."""
        return thread_id is None and self._is_empty_text_block(element)

    def _is_mixed_text_like(self, el: Element) -> bool:
        """Return True when a text-like element holds inline runs rather than one plain or formatted text."""
        if el.tagName == DocLangToken.TEXT.value and self._checkbox_text_block(el) is not None:
            return False
        element_children = [
            node for node in el.childNodes if isinstance(node, Element) and not self._is_element_head_tag(node)
        ]
        thread_id = self._extract_thread_id(el)
        simple_text = self._get_children_simple_text_block(el)
        # an element without any content is an empty item, not a (childless) inline group
        if simple_text is None and self._is_empty_item(el, thread_id=thread_id):
            return False
        return len(element_children) > 1 or (simple_text is None and thread_id is None)

    def _parse_text_like(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        """Parse text-like tokens (text, caption, footnotes, code, formula)."""
        if self._is_mixed_text_like(el):
            self._parse_mixed_text_like(doc=doc, el=el, parent=parent)
            return

        element_children = [
            node for node in el.childNodes if isinstance(node, Element) and not self._is_element_head_tag(node)
        ]
        thread_id = self._extract_thread_id(el)
        is_empty = self._get_children_simple_text_block(el) is None and self._is_empty_item(el, thread_id=thread_id)
        checkbox_block = self._checkbox_text_block(el) if el.tagName == DocLangToken.TEXT.value else None

        prov_list = self._extract_provenance(doc=doc, el=el)
        content_layer = self._extract_layer(el=el)
        # A run inside an inline group owns its edge whitespace; a block host does not.
        text, formatting = (
            (checkbox_block[1], None)
            if checkbox_block is not None
            else self._extract_text_with_formatting(el, trim=not isinstance(parent, InlineGroup))
        )
        if not text and not is_empty and checkbox_block is None:
            if (
                thread_id
                and (existing := self._get_thread_item(thread_id, host=el.tagName)) is not None
                and isinstance(existing, TextItem)
            ):
                if prov_list:
                    self._merge_threaded_text_item(text="", prov_list=prov_list, existing=existing)
                self._source_recorder.bind_item(el, existing)
            return

        nm = el.tagName

        # Handle code separately (language + content extraction)
        if nm == DocLangToken.CODE.value:
            code_text, lang_label = self._extract_code_content_and_language(el)
            if (
                thread_id
                and (existing := self._get_thread_item(thread_id, host=nm)) is not None
                and isinstance(existing, CodeItem)
            ):
                self._merge_threaded_text_item(text=code_text, prov_list=prov_list, existing=existing)
                self._source_recorder.bind_item(el, existing)
                return
            item = doc.add_code(
                text=code_text,
                hyperlink=self._extract_hyperlink(el),
                code_language=lang_label,
                parent=parent,
                prov=(prov_list[0] if prov_list else None),
                content_layer=content_layer,
            )
            self._apply_initial_text_provenance(item, text=code_text, prov_list=prov_list)
            for caption in self._extract_captions(doc=doc, el=el):
                item.captions.append(caption.get_ref())
            if thread_id:
                self._register_thread(thread_id=thread_id, host=nm, item=item)
            self._apply_custom_meta_from_element(item=item, el=el)

        # Map text-like tokens to text item labels
        elif nm in (
            text_label_map := {
                DocLangToken.TEXT.value: DocItemLabel.TEXT,
                DocLangToken.CAPTION.value: DocItemLabel.CAPTION,
                DocLangToken.FOOTNOTE.value: DocItemLabel.FOOTNOTE,
                DocLangToken.PAGE_HEADER.value: DocItemLabel.PAGE_HEADER,
                DocLangToken.PAGE_FOOTER.value: DocItemLabel.PAGE_FOOTER,
                DocLangToken.BOLD.value: DocItemLabel.TEXT,
                DocLangToken.ITALIC.value: DocItemLabel.TEXT,
                DocLangToken.UNDERLINE.value: DocItemLabel.TEXT,
                DocLangToken.STRIKETHROUGH.value: DocItemLabel.TEXT,
                DocLangToken.SUBSCRIPT.value: DocItemLabel.TEXT,
                DocLangToken.SUPERSCRIPT.value: DocItemLabel.TEXT,
                DocLangToken.RTL.value: DocItemLabel.TEXT,
                DocLangToken.HANDWRITING.value: DocItemLabel.HANDWRITTEN_TEXT,
                DocLangToken.CONTENT.value: DocItemLabel.TEXT,
            }
        ):
            is_bold = nm == DocLangToken.BOLD.value
            is_italic = nm == DocLangToken.ITALIC.value
            is_underline = nm == DocLangToken.UNDERLINE.value
            is_strikethrough = nm == DocLangToken.STRIKETHROUGH.value
            is_subscript = nm == DocLangToken.SUBSCRIPT.value
            is_superscript = nm == DocLangToken.SUPERSCRIPT.value

            if is_bold or is_italic or is_underline or is_strikethrough or is_subscript or is_superscript:
                formatting = formatting or Formatting()
                if is_bold:
                    formatting.bold = True
                elif is_italic:
                    formatting.italic = True
                elif is_underline:
                    formatting.underline = True
                elif is_strikethrough:
                    formatting.strikethrough = True
                elif is_subscript:
                    formatting.script = Script.SUB
                elif is_superscript:
                    formatting.script = Script.SUPER
            label = text_label_map[nm]
            if nm == DocLangToken.TEXT.value and any(
                c.tagName == DocLangToken.HANDWRITING.value for c in element_children
            ):
                label = DocItemLabel.HANDWRITTEN_TEXT
            elif checkbox_block is not None:
                label = self._checkbox_label(checkbox_block[0])
            if (
                thread_id
                and (existing := self._get_thread_item(thread_id, host=nm)) is not None
                and isinstance(existing, TextItem)
            ):
                self._merge_threaded_text_item(text=text, prov_list=prov_list, existing=existing)
                self._source_recorder.bind_item(el, existing)
                return
            item = doc.add_text(
                label=label,
                text=text,
                parent=parent,
                prov=(prov_list[0] if prov_list else None),
                formatting=formatting,
                hyperlink=self._extract_hyperlink(el),
                content_layer=content_layer,
            )
            self._apply_initial_text_provenance(item, text=text, prov_list=prov_list)
            if thread_id:
                self._register_thread(thread_id=thread_id, host=nm, item=item)
            self._apply_custom_meta_from_element(item=item, el=el)

        elif nm == DocLangToken.FORMULA.value:
            if (
                thread_id
                and (existing := self._get_thread_item(thread_id, host=nm)) is not None
                and isinstance(existing, FormulaItem)
            ):
                self._merge_threaded_text_item(text=text, prov_list=prov_list, existing=existing)
                self._source_recorder.bind_item(el, existing)
                return
            item = doc.add_formula(
                text=text,
                hyperlink=self._extract_hyperlink(el),
                parent=parent,
                prov=(prov_list[0] if prov_list else None),
                formatting=formatting,
            )
            self._apply_initial_text_provenance(item, text=text, prov_list=prov_list)
            if thread_id:
                self._register_thread(thread_id=thread_id, host=nm, item=item)
            self._apply_custom_meta_from_element(item=item, el=el)
        else:
            return

        self._source_recorder.bind_item(el, item)

    def _extract_code_content_and_language(self, el: Element) -> tuple[str, CodeLanguageLabel]:
        """Extract code content and language from a <code> element."""
        lang_label = CodeLanguageLabel.UNKNOWN
        for node in el.childNodes:
            if isinstance(node, Element) and node.tagName == DocLangToken.LABEL.value:
                label_val = node.getAttribute(DocLangAttributeKey.VALUE.value)
                if label_val:
                    lang_label = _code_language_label_from_doclang(label_val)
                break
        parts: list[str] = []
        for node in el.childNodes:
            if isinstance(node, Text):
                parts.append(node.data)
            elif isinstance(node, Element):
                nm_child = node.tagName
                if self._is_element_head_tag(node):
                    continue
                elif nm_child == DocLangToken.BR.value:
                    parts.append("\n")
                else:
                    parts.append(self._collect_text(node))

        return "".join(parts), lang_label

    def _parse_heading(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        lvl_txt = el.getAttribute(DocLangAttributeKey.LEVEL.value) or "1"
        try:
            level = int(lvl_txt)
        except Exception:
            level = 1
        # Extract provenance from heading token (if any)
        prov_list = self._extract_provenance(doc=doc, el=el)
        content_layer = self._extract_layer(el=el)
        text = self._get_text(el)
        thread_id = self._extract_thread_id(el)
        # An element without any content is an empty heading, as for text-like elements.
        if text or self._is_empty_item(el, thread_id=thread_id):
            # Flattening a heading with linked runs discards each run's target. The runs
            # then carry the links, including the heading's own (see _extract_hyperlink).
            _, body_nodes = self._split_element_children_head_body(el)
            has_linked_runs = self._get_children_simple_text_block(el) is None and any(
                isinstance(n, Element) and n.getElementsByTagName(DocLangToken.HREF.value) for n in body_nodes
            )
            heading_text = "" if has_linked_runs else text
            heading_link = None if has_linked_runs else self._extract_hyperlink(el)
            if (
                thread_id
                and (existing := self._get_thread_item(thread_id, host=DocLangToken.HEADING.value)) is not None
                and isinstance(existing, TextItem)
            ):
                self._merge_threaded_text_item(text=text, prov_list=prov_list, existing=existing)
                self._source_recorder.bind_item(el, existing)
                return
            # Level 1 maps to TitleItem, level > 1 maps to SectionHeaderItem with level-1
            if level == 1:
                item = doc.add_title(
                    text=heading_text,
                    hyperlink=heading_link,
                    parent=parent,
                    prov=(prov_list[0] if prov_list else None),
                    content_layer=content_layer,
                )
            else:
                item = doc.add_heading(
                    text=heading_text,
                    hyperlink=heading_link,
                    level=level - 1,
                    parent=parent,
                    prov=(prov_list[0] if prov_list else None),
                    content_layer=content_layer,
                )
            self._apply_initial_text_provenance(item, text=heading_text, prov_list=prov_list)
            if has_linked_runs:
                self._parse_inline_group(doc=doc, el=el, parent=item, nodes=body_nodes)
            if thread_id:
                self._register_thread(thread_id=thread_id, host=DocLangToken.HEADING.value, item=item)
            self._apply_custom_meta_from_element(item=item, el=el)
            self._source_recorder.bind_item(el, item)

    def _parse_field_heading(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        lvl_txt = el.getAttribute(DocLangAttributeKey.LEVEL.value) or "1"
        try:
            level = int(lvl_txt)
        except Exception:
            level = 1
        prov_list = self._extract_provenance(doc=doc, el=el)
        content_layer = self._extract_layer(el=el)
        text = self._get_text(el)
        thread_id = self._extract_thread_id(el)
        # An element without any content is an empty field heading, as for headings.
        if text or self._is_empty_item(el, thread_id=thread_id):
            if (
                thread_id
                and (existing := self._get_thread_item(thread_id, host=DocLangToken.FIELD_HEADING.value)) is not None
                and isinstance(existing, TextItem)
            ):
                self._merge_threaded_text_item(text=text, prov_list=prov_list, existing=existing)
                self._source_recorder.bind_item(el, existing)
                return
            item = doc.add_field_heading(
                text=text,
                level=level,
                parent=parent,
                prov=(prov_list[0] if prov_list else None),
                content_layer=content_layer,
            )
            self._apply_initial_text_provenance(item, text=text, prov_list=prov_list)
            if thread_id:
                self._register_thread(thread_id=thread_id, host=DocLangToken.FIELD_HEADING.value, item=item)
            self._source_recorder.bind_item(el, item)

    _FIELD_INLINE_BODY_TAGS: ClassVar[frozenset[str]] = frozenset(
        {
            DocLangToken.CONTENT.value,
            DocLangToken.BOLD.value,
            DocLangToken.ITALIC.value,
            DocLangToken.UNDERLINE.value,
            DocLangToken.STRIKETHROUGH.value,
            DocLangToken.SUBSCRIPT.value,
            DocLangToken.SUPERSCRIPT.value,
            DocLangToken.HANDWRITING.value,
            DocLangToken.RTL.value,
            DocLangToken.BR.value,
            DocLangToken.CHECKBOX.value,
            DocLangToken.FIELD_HINT.value,
        }
    )

    def _dispatch_body_nodes(
        self,
        *,
        doc: DoclingDocument,
        body_nodes: Sequence[Node],
        parent: NodeItem,
    ) -> None:
        """Dispatch element-body children under ``parent``."""
        for node in body_nodes:
            if isinstance(node, Element):
                self._dispatch_element(doc=doc, el=node, parent=parent)
            elif isinstance(node, Text) and node.data.strip(_XML_WHITESPACE):
                doc.add_text(label=DocItemLabel.TEXT, text=node.data.strip(_XML_WHITESPACE), parent=parent)

    def _meaningful_body_nodes(self, body_nodes: Sequence[Node]) -> list[Node]:
        return [
            node
            for node in body_nodes
            if isinstance(node, Element) or (isinstance(node, Text) and node.data.strip(_XML_WHITESPACE))
        ]

    def _is_field_inline_body(self, body_nodes: Sequence[Node]) -> bool:
        meaningful = self._meaningful_body_nodes(body_nodes)
        if not meaningful:
            return False
        for node in meaningful:
            if isinstance(node, Text):
                continue
            if isinstance(node, Element) and node.tagName not in self._FIELD_INLINE_BODY_TAGS:
                return False
        return True

    @staticmethod
    def _field_value_kind(el: Element) -> Literal["read_only", "fillable"]:
        if el.getAttribute(DocLangAttributeKey.CLASS.value) == "fillable":
            return "fillable"
        return "read_only"

    def _parse_field_region(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        prov_list = self._extract_provenance(doc=doc, el=el)
        fri = doc.add_field_region(
            parent=parent,
            prov=(prov_list[0] if prov_list else None),
        )
        for prov in prov_list[1:]:
            fri.prov.append(prov)
        self._source_recorder.bind_item(el, fri)
        _, body_nodes = self._split_element_children_head_body(el)
        self._dispatch_body_nodes(doc=doc, body_nodes=body_nodes, parent=fri)

    def _parse_field_item(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        prov_list = self._extract_provenance(doc=doc, el=el)
        content_layer = self._extract_layer(el=el)
        fi = doc.add_field_item(
            parent=parent,
            prov=(prov_list[0] if prov_list else None),
            content_layer=content_layer,
        )
        for prov in prov_list[1:]:
            fi.prov.append(prov)
        self._source_recorder.bind_item(el, fi)
        _, body_nodes = self._split_element_children_head_body(el)
        self._dispatch_body_nodes(doc=doc, body_nodes=body_nodes, parent=fi)

    def _parse_field_key(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        self._parse_field_kv(doc=doc, el=el, parent=parent, is_value=False)

    def _parse_field_value(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        self._parse_field_kv(doc=doc, el=el, parent=parent, is_value=True)

    @staticmethod
    def _checkbox_label(el: Element) -> DocItemLabel:
        if el.getAttribute(DocLangAttributeKey.CLASS.value) == DocLangAttributeValue.SELECTED.value:
            return DocItemLabel.CHECKBOX_SELECTED
        return DocItemLabel.CHECKBOX_UNSELECTED

    def _parse_checkbox(
        self,
        *,
        doc: DoclingDocument,
        el: Element,
        parent: NodeItem | None,
        text: str = "",
        formatting: Formatting | None = None,
    ) -> None:
        """Add a checkbox item.

        A checkbox item's text is the plain run right after the symbol, verbatim: as a space there is
        part of the reading, ``<checkbox/> y`` gives ``" y"`` and ``<checkbox/>y`` gives ``"y"``.
        """
        item = doc.add_text(label=self._checkbox_label(el), text=text, parent=parent, formatting=formatting)
        self._source_recorder.bind_item(el, item)

    def _plain_run_text(self, node: Node) -> str | None:
        """Return the text of a plain run, i.e. a text node or ``<content>``, or None for anything else."""
        if isinstance(node, Text):
            return node.data
        if isinstance(node, Element) and node.tagName == DocLangToken.CONTENT.value:
            return self._collect_text(node)
        return None

    def _checkbox_text_block(self, el: Element) -> tuple[Element, str] | None:
        """Return the checkbox and its text when the body of ``el`` holds nothing else."""
        _, body_nodes = self._split_element_children_head_body(el)
        nodes = [n for n in body_nodes if isinstance(n, Element) or (isinstance(n, Text) and n.data)]
        if not nodes or not isinstance(nodes[0], Element) or nodes[0].tagName != DocLangToken.CHECKBOX.value:
            return None
        if len(nodes) == 1:
            return nodes[0], ""
        if len(nodes) == 2 and (text := self._plain_run_text(nodes[1])) is not None:
            return nodes[0], text
        return None

    def _parse_field_hint(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        prov_list = self._extract_provenance(doc=doc, el=el)
        content_layer = self._extract_layer(el=el)
        text, formatting = self._extract_text_with_formatting(el)
        if not text:
            return
        item = doc.add_field_hint(
            text=text,
            parent=parent,
            prov=(prov_list[0] if prov_list else None),
            content_layer=content_layer,
            formatting=formatting,
        )
        self._apply_initial_text_provenance(item, text=text, prov_list=prov_list)
        self._source_recorder.bind_item(el, item)

    def _field_kv_needs_inline_container(self, body_nodes: Sequence[Node]) -> bool:
        """True when key/value body must become an inline group, not flat text."""
        meaningful = self._meaningful_body_nodes(body_nodes)
        element_children = [node for node in meaningful if isinstance(node, Element)]
        if not self._is_field_inline_body(body_nodes):
            return False
        if len(element_children) > 1:
            return True
        if any(node.tagName == DocLangToken.CHECKBOX.value for node in element_children):
            return True
        if element_children and any(isinstance(node, Text) for node in meaningful):
            return True
        return False

    def _parse_field_kv(
        self,
        *,
        doc: DoclingDocument,
        el: Element,
        parent: NodeItem | None,
        is_value: bool,
    ) -> None:
        """Parse ``<key>`` / ``<value>`` into field key or value items."""
        prov_list = self._extract_provenance(doc=doc, el=el)
        content_layer = self._extract_layer(el=el)
        kind = self._field_value_kind(el) if is_value else "read_only"
        _, body_nodes = self._split_element_children_head_body(el)
        simple_text = self._get_children_simple_text_block(el)
        needs_inline = self._field_kv_needs_inline_container(body_nodes)

        if simple_text is not None and not needs_inline:
            text, formatting = self._extract_text_with_formatting(el)
            if is_value:
                item = doc.add_field_value(
                    text=text,
                    parent=parent,
                    prov=(prov_list[0] if prov_list else None),
                    content_layer=content_layer,
                    formatting=formatting,
                    kind=kind,
                )
            else:
                item = doc.add_field_key(
                    text=text,
                    parent=parent,
                    prov=(prov_list[0] if prov_list else None),
                    content_layer=content_layer,
                    formatting=formatting,
                )
            self._apply_initial_text_provenance(item, text=text, prov_list=prov_list)
            self._apply_custom_meta_from_element(item=item, el=el)
            self._source_recorder.bind_item(el, item)
            return

        if needs_inline:
            if is_value:
                item = doc.add_field_value(
                    text="",
                    parent=parent,
                    prov=(prov_list[0] if prov_list else None),
                    content_layer=content_layer,
                    kind=kind,
                )
            else:
                item = doc.add_field_key(
                    text="",
                    parent=parent,
                    prov=(prov_list[0] if prov_list else None),
                    content_layer=content_layer,
                )
            inline_group = doc.add_inline_group(parent=item)
            self._parse_inline_runs(doc=doc, nodes=body_nodes, parent=inline_group, formatting=None)
            self._apply_initial_text_provenance(item, text="", prov_list=prov_list)
            self._apply_custom_meta_from_element(item=item, el=el)
            self._source_recorder.bind_item(el, item)
            return

        if is_value:
            item = doc.add_field_value(
                text="",
                parent=parent,
                prov=(prov_list[0] if prov_list else None),
                content_layer=content_layer,
                kind=kind,
            )
        else:
            item = doc.add_field_key(
                text="",
                parent=parent,
                prov=(prov_list[0] if prov_list else None),
                content_layer=content_layer,
            )
        for node in body_nodes:
            if isinstance(node, Element):
                self._dispatch_element(doc=doc, el=node, parent=item)
            elif isinstance(node, Text) and node.data.strip(_XML_WHITESPACE):
                doc.add_text(label=DocItemLabel.TEXT, text=node.data.strip(_XML_WHITESPACE), parent=item)
        self._apply_initial_text_provenance(item, text="", prov_list=prov_list)
        self._apply_custom_meta_from_element(item=item, el=el)
        self._source_recorder.bind_item(el, item)

    def _first_non_whitespace_node(self, nodes: Sequence[Node]) -> Node | None:
        """Return the first node that is not whitespace-only text."""
        for node in nodes:
            if isinstance(node, Text) and not node.data.strip(_XML_WHITESPACE):
                continue
            return node
        return None

    def _token_category(self, tag: str) -> DocLangCategory | None:
        try:
            return DocLangVocabulary._get_category(DocLangToken(tag))
        except ValueError:
            return None

    def _is_element_head_tag(self, el: Element) -> bool:
        """Return True when ``el`` is an element allowed in an element head."""
        return el.tagName in _ELEMENT_HEAD_TAGS

    def _is_ignorable_head_whitespace(self, node: Node) -> bool:
        return isinstance(node, Text) and not node.data.strip(_XML_WHITESPACE)

    def _split_element_children_head_body(
        self,
        el: Element,
        *,
        body_starts_at: Callable[[Node], bool] | None = None,
    ) -> tuple[list[Node], list[Node]]:
        """Split immediate children into element-head prefix and body."""
        head_nodes: list[Node] = []
        body_nodes: list[Node] = []
        in_body = False

        for node in el.childNodes:
            if not in_body:
                if body_starts_at is not None and body_starts_at(node):
                    in_body = True
                    body_nodes.append(node)
                    continue
                if self._is_ignorable_head_whitespace(node):
                    head_nodes.append(node)
                    continue
                if isinstance(node, Element) and self._is_element_head_tag(node):
                    head_nodes.append(node)
                    continue
                in_body = True
                body_nodes.append(node)
            else:
                body_nodes.append(node)

        return head_nodes, body_nodes

    def _nodes_to_xml(self, nodes: Sequence[Node]) -> str:
        """Serialize a node sequence to XML/text (unwrap ``<content>`` elements)."""
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, Text):
                # DOM parsing resolves entities and CDATA to plain character data.
                # Escape it before placing the fragment in XML that will be reparsed.
                parts.append(escape(node.data))
            elif isinstance(node, Element):
                if node.tagName == DocLangToken.CONTENT.value:
                    parts.append(self._nodes_to_xml(node.childNodes))
                else:
                    parts.append(node.toxml())
        return "".join(parts)

    _LIST_ITEM_VIRTUAL_TEXT_CONTENT_TAGS: ClassVar[frozenset[str]] = frozenset(
        {
            DocLangToken.CONTENT.value,
            DocLangToken.BOLD.value,
            DocLangToken.ITALIC.value,
            DocLangToken.UNDERLINE.value,
            DocLangToken.STRIKETHROUGH.value,
            DocLangToken.SUPERSCRIPT.value,
            DocLangToken.SUBSCRIPT.value,
            DocLangToken.HANDWRITING.value,
            DocLangToken.RTL.value,
            DocLangToken.BR.value,
            DocLangToken.CHECKBOX.value,
        }
    )

    # Head tokens that do not make the text of a list item complex.
    _LIST_ITEM_TEXT_HEAD_TAGS: ClassVar[frozenset[str]] = frozenset(
        {
            DocLangToken.LOCATION.value,
            DocLangToken.LAYER.value,
            DocLangToken.DESCRIPTION.value,
            DocLangToken.SUMMARY.value,
            DocLangToken.CUSTOM.value,
        }
    )
    _LIST_ITEM_SEGMENT_SIBLING_TAGS: ClassVar[frozenset[str]] = frozenset(
        {
            DocLangToken.LIST.value,
            DocLangToken.PICTURE.value,
        }
    )

    def _is_list_item_virtual_text(self, nodes: Sequence[Node]) -> bool:
        """Decide whether list-item content after ``<ldiv>`` is virtual ``<text>``.

        Inspect the first non-whitespace node after the delimiter:
        - element head tokens, raw text, ``<content>``, or inline formatting → virtual text
        - semantic/grouping elements (``<text>``, ``<code>``, ``<list>``, …) → not virtual text

        Raw text or a text-level element anywhere makes it virtual text too, so that a leading
        ``<code>`` stays inline, as in the whitespace rules (see ``_is_virtual_text``).
        """
        if _is_virtual_text(nodes):
            return True
        first = self._first_non_whitespace_node(nodes)
        if first is None:
            return False
        if isinstance(first, Text):
            return True
        if not isinstance(first, Element):
            return False
        if self._is_element_head_tag(first):
            return True
        if first.tagName in self._LIST_ITEM_VIRTUAL_TEXT_CONTENT_TAGS:
            return True
        category = self._token_category(first.tagName)
        if category in {DocLangCategory.FORMATTING, DocLangCategory.CONTENT}:
            return True
        return category not in {DocLangCategory.SEMANTIC, DocLangCategory.GROUPING}

    def _content_nodes_after_list_item_head(self, nodes: Sequence[Node]) -> list[Node]:
        """Drop leading property/head tokens; keep virtual-text body nodes."""
        content_nodes: list[Node] = []
        skipping_head = True
        for node in nodes:
            if skipping_head:
                if isinstance(node, Text) and not node.data.strip(_XML_WHITESPACE):
                    continue
                if isinstance(node, Element) and self._is_element_head_tag(node):
                    continue
                skipping_head = False
            content_nodes.append(node)
        return content_nodes

    def _split_virtual_text_leading_text(self, nodes: Sequence[Node]) -> tuple[str, list[Node]]:
        """Split virtual-text body into leading plain text and remaining nodes."""
        text_parts: list[str] = []
        rest_start = 0
        for i, node in enumerate(nodes):
            if isinstance(node, Text):
                text_parts.append(node.data)
                rest_start = i + 1
            elif isinstance(node, Element) and node.tagName == DocLangToken.CONTENT.value:
                text_parts.append(self._get_text(node))
                rest_start = i + 1
            else:
                break
        leading = "".join(text_parts)
        rest = [
            node for node in nodes[rest_start:] if not (isinstance(node, Text) and not node.data.strip(_XML_WHITESPACE))
        ]
        return leading, rest

    def _parse_list_item_virtual_text(
        self,
        *,
        doc: DoclingDocument,
        el: Element,
        li_group: ListGroup,
        ordered: bool,
        marker_text: str,
        all_content_nodes: Sequence[Node],
    ) -> None:
        """Parse list-item body emitted as virtual ``<text>`` after ``<ldiv>``."""
        prov_list = self._provenance_from_location_nodes(doc=doc, nodes=all_content_nodes)
        body_nodes = self._content_nodes_after_list_item_head(all_content_nodes)
        leading_text, rest_nodes = self._split_virtual_text_leading_text(body_nodes)
        rest_elements = [node for node in rest_nodes if isinstance(node, Element)]

        if (
            rest_elements
            and len(rest_elements) == len(rest_nodes)
            and all(el.tagName in self._LIST_ITEM_SEGMENT_SIBLING_TAGS for el in rest_elements)
        ):
            li = self._add_list_item_with_provenance(
                doc=doc,
                text=leading_text,
                parent=li_group,
                enumerated=ordered,
                marker=marker_text,
                prov_list=prov_list,
            )
            for content_el in rest_elements:
                self._dispatch_element(doc=doc, el=content_el, parent=li)
        elif not rest_nodes and leading_text:
            self._add_list_item_with_provenance(
                doc=doc,
                text=leading_text,
                parent=li_group,
                enumerated=ordered,
                marker=marker_text,
                prov_list=prov_list,
            )
        elif self._is_simple_virtual_text_nodes(body_nodes):
            text = self._get_text_from_nodes(body_nodes)
            self._add_list_item_with_provenance(
                doc=doc,
                text=text,
                parent=li_group,
                enumerated=ordered,
                marker=marker_text,
                prov_list=prov_list,
            )
        else:
            li = self._add_list_item_with_provenance(
                doc=doc,
                text="",
                parent=li_group,
                enumerated=ordered,
                marker=marker_text,
                prov_list=prov_list,
            )
            if body_nodes:
                self._parse_inline_group(doc=doc, el=el, parent=li, nodes=body_nodes)

    def _is_simple_virtual_text_nodes(self, nodes: Sequence[Node]) -> bool:
        """True when virtual-text body is plain text (optionally via ``<content>``)."""
        for node in nodes:
            if isinstance(node, Text):
                continue
            if isinstance(node, Element):
                if node.tagName == DocLangToken.CONTENT.value:
                    continue
                return False
        return any(
            (isinstance(node, Text) and node.data.strip(_XML_WHITESPACE))
            or (isinstance(node, Element) and node.tagName == DocLangToken.CONTENT.value)
            for node in nodes
        )

    def _get_text_from_nodes(self, nodes: Sequence[Node]) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, Text):
                parts.append(node.data)
            elif isinstance(node, Element) and node.tagName == DocLangToken.CONTENT.value:
                parts.append(self._get_text(node))
        return "".join(parts)

    def _provenance_from_location_nodes(self, *, doc: DoclingDocument, nodes: Sequence[Node]) -> list[ProvenanceItem]:
        """Collect ``<location>`` quartets from a flat node sequence (element head)."""
        values: list[int] = []
        res_for_group: int | None = None
        provs: list[ProvenanceItem] = []

        for node in nodes:
            if not isinstance(node, Element) or node.tagName != DocLangToken.LOCATION.value:
                continue
            try:
                v = int(node.getAttribute(DocLangAttributeKey.VALUE.value) or "0")
            except Exception:
                v = 0
            try:
                r = int(node.getAttribute(DocLangAttributeKey.RESOLUTION.value) or str(self._default_resolution))
            except Exception:
                r = self._default_resolution
            values.append(v)
            res_for_group = r
            if len(values) == 4:
                self._ensure_page_exists(
                    doc=doc,
                    page_no=self._page_no,
                    resolution=res_for_group or self._default_resolution,
                )
                l = float(min(values[0], values[2]))
                t = float(min(values[1], values[3]))
                rgt = float(max(values[0], values[2]))
                btm = float(max(values[1], values[3]))
                bbox = BoundingBox.from_tuple((l, t, rgt, btm), origin=CoordOrigin.TOPLEFT)
                provs.append(ProvenanceItem(page_no=self._page_no, bbox=bbox, charspan=(0, 0)))
                values = []
                res_for_group = None

        return provs

    def _add_list_item_with_provenance(
        self,
        *,
        doc: DoclingDocument,
        text: str,
        parent: NodeItem,
        enumerated: bool,
        marker: str,
        prov_list: list[ProvenanceItem],
    ) -> ListItem:
        item = doc.add_list_item(
            text=text,
            parent=parent,
            enumerated=enumerated,
            marker=marker,
            prov=(prov_list[0] if prov_list else None),
        )
        self._apply_initial_text_provenance(item, text=text, prov_list=prov_list)
        return item

    def _parse_list(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        ordered = el.getAttribute(DocLangAttributeKey.CLASS.value) == DocLangAttributeValue.ORDERED.value
        list_head_nodes = [node for node in el.childNodes if isinstance(node, Element)]
        thread_id = self._extract_thread_id_from_nodes(list_head_nodes)
        if (
            thread_id
            and (existing := self._get_thread_item(thread_id, host=DocLangToken.LIST.value)) is not None
            and isinstance(existing, ListGroup)
        ):
            li_group = existing
        else:
            li_group = doc.add_list_group(parent=parent)
            if thread_id:
                self._register_thread(thread_id=thread_id, host=DocLangToken.LIST.value, item=li_group)
        self._source_recorder.bind_item(el, li_group)
        actual_children = [
            ch for ch in el.childNodes if isinstance(ch, Element) and ch.tagName not in {DocLangToken.LOCATION.value}
        ]

        # Find all ldiv boundaries (delimiters)
        boundaries = [
            i for i, n in enumerate(actual_children) if isinstance(n, Element) and n.tagName == DocLangToken.LDIV.value
        ]

        # Create ranges: each range is from an ldiv to the next ldiv (or end)
        ranges = [
            (
                boundaries[i],
                (boundaries[i + 1] if i < len(boundaries) - 1 else len(actual_children)),
            )
            for i in range(len(boundaries))
        ]

        for start, end in ranges:
            # The ldiv element itself
            ldiv_el = actual_children[start]
            # Source-map-only: identify the ListItem created by this delimiter.
            child_count = len(li_group.children)

            # Extract marker if present within the ldiv
            marker_text = ""
            for ch in ldiv_el.childNodes:
                if isinstance(ch, Element) and ch.tagName == DocLangToken.MARKER.value:
                    marker_text = self._get_text(ch)
                    break

            # Get ALL nodes (including Text nodes) between this ldiv and the next
            # We need to check the original childNodes, not just actual_children
            ldiv_index_in_all = list(el.childNodes).index(ldiv_el)
            next_ldiv_index = None
            if end < len(actual_children):
                next_ldiv_index = list(el.childNodes).index(actual_children[end])

            # Get all nodes between ldivs (including Text nodes and head tokens)
            if next_ldiv_index is not None:
                all_content_nodes = list(el.childNodes)[ldiv_index_in_all + 1 : next_ldiv_index]
            else:
                all_content_nodes = list(el.childNodes)[ldiv_index_in_all + 1 :]

            # Content elements come after the ldiv (start+1 to end) - only Element nodes,
            # excluding property tokens that may appear between ldiv and body content.
            content_elements = [
                node
                for node in actual_children[start + 1 : end]
                if not (isinstance(node, Element) and self._is_element_head_tag(node))
            ]

            is_virtual_text = self._is_list_item_virtual_text(all_content_nodes)

            if self._first_non_whitespace_node(all_content_nodes) is None:
                # Empty list item (just ldiv, no content)
                doc.add_list_item(
                    text="",
                    parent=li_group,
                    enumerated=ordered,
                    marker=marker_text,
                )
            elif is_virtual_text:
                self._parse_list_item_virtual_text(
                    doc=doc,
                    el=el,
                    li_group=li_group,
                    ordered=ordered,
                    marker_text=marker_text,
                    all_content_nodes=all_content_nodes,
                )
            elif len(content_elements) == 1 and isinstance(content_elements[0], Element):
                # Single element after ldiv
                content_el = content_elements[0]
                if content_el.tagName == DocLangToken.TEXT.value:
                    # Check if it's a simple text item or has complex content (code, formula, etc.)
                    element_children = [
                        node
                        for node in content_el.childNodes
                        if isinstance(node, Element) and node.tagName not in self._LIST_ITEM_TEXT_HEAD_TAGS
                    ]

                    # If it has complex content (multiple elements or non-simple content), dispatch it
                    if len(element_children) > 1 or self._get_children_simple_text_block(content_el) is None:
                        # Complex content - create empty list item and dispatch the text element
                        li = doc.add_list_item(
                            text="",
                            parent=li_group,
                            enumerated=ordered,
                            marker=marker_text,
                        )
                        self._parse_list_item_text(doc=doc, el=content_el, item=li)
                    else:
                        # Simple text item
                        prov_list = self._extract_provenance(doc=doc, el=content_el)
                        text = self._get_text(content_el)
                        doc.add_list_item(
                            text=text,
                            parent=li_group,
                            enumerated=ordered,
                            marker=marker_text,
                            prov=(prov_list[0] if prov_list else None),
                            hyperlink=self._extract_hyperlink(content_el),
                        )
                else:
                    # Other single element (heading, code, nested list, etc.)
                    li = doc.add_list_item(
                        text="",
                        parent=li_group,
                        enumerated=ordered,
                        marker=marker_text,
                    )
                    self._dispatch_element(doc=doc, el=content_el, parent=li)
            else:
                # Multiple content elements after ldiv
                # Special case: if first element is a simple <text> and remaining are <list> elements,
                # treat the text as the ListItem's text (collapsed representation)
                first_el = content_elements[0]
                remaining_els = content_elements[1:]

                if (
                    isinstance(first_el, Element)
                    and first_el.tagName == DocLangToken.TEXT.value
                    and all(
                        isinstance(el, Element) and el.tagName in self._LIST_ITEM_SEGMENT_SIBLING_TAGS
                        for el in remaining_els
                    )
                ):
                    # Check if the text element is simple (no complex content)
                    element_children = [
                        node
                        for node in first_el.childNodes
                        if isinstance(node, Element) and node.tagName not in self._LIST_ITEM_TEXT_HEAD_TAGS
                    ]

                    if len(element_children) <= 1 and self._get_children_simple_text_block(first_el) is not None:
                        # Simple text - use it as the ListItem's text
                        prov_list = self._extract_provenance(doc=doc, el=first_el)
                        text = self._get_text(first_el)
                        li = doc.add_list_item(
                            text=text,
                            parent=li_group,
                            enumerated=ordered,
                            marker=marker_text,
                            prov=(prov_list[0] if prov_list else None),
                            hyperlink=self._extract_hyperlink(first_el),
                        )
                        # Dispatch the nested list(s) as children
                        for content_el in remaining_els:
                            self._dispatch_element(doc=doc, el=content_el, parent=li)
                    else:
                        # Complex text content - dispatch all elements
                        li = doc.add_list_item(
                            text="",
                            parent=li_group,
                            enumerated=ordered,
                            marker=marker_text,
                        )
                        self._parse_list_item_text(doc=doc, el=first_el, item=li)
                        for content_el in remaining_els:
                            self._dispatch_element(doc=doc, el=content_el, parent=li)
                else:
                    # General case: dispatch all elements as children
                    li = doc.add_list_item(
                        text="",
                        parent=li_group,
                        enumerated=ordered,
                        marker=marker_text,
                    )
                    for content_el in content_elements:
                        self._dispatch_element(doc=doc, el=content_el, parent=li)

            if len(li_group.children) > child_count:
                item = li_group.children[child_count].resolve(doc)
                if isinstance(item, ListItem):
                    self._source_recorder.bind_item(ldiv_el, item)
                    self._apply_list_item_meta(
                        doc=doc, item=item, content_nodes=all_content_nodes, content_elements=content_elements
                    )

    def _parse_list_item_text(self, *, doc: DoclingDocument, el: Element, item: ListItem) -> None:
        """Parse the ``<text>`` that holds the text of a list item, whose content is more than one plain run."""
        prov_list = self._extract_provenance(doc=doc, el=el)
        if not prov_list or not self._is_mixed_text_like(el):
            self._dispatch_element(doc=doc, el=el, parent=item)
            return
        # The location is that of the list item: its runs need no text item in between.
        item.prov = [prov_list[0]]
        self._apply_initial_text_provenance(item, text="", prov_list=prov_list)
        self._parse_host_runs(doc=doc, el=el, item=item)
        self._source_recorder.bind_item(el, item)

    def _apply_list_item_meta(
        self,
        *,
        doc: DoclingDocument,
        item: ListItem,
        content_nodes: Sequence[Node],
        content_elements: Sequence[Element],
    ) -> None:
        """Restore the meta of a list item from its head after ``<ldiv>``, or from the ``<text>`` that holds its text."""
        body_nodes = self._content_nodes_after_list_item_head(content_nodes)
        self._apply_meta_from_head_nodes(item=item, head_nodes=content_nodes[: len(content_nodes) - len(body_nodes)])
        if item.meta is not None or not content_elements:
            return
        first_el = content_elements[0]
        if first_el.tagName == DocLangToken.TEXT.value:
            # A <text> that became an item of its own has its meta already.
            if item.text or (item.children and isinstance(item.children[0].resolve(doc), InlineGroup)):
                self._apply_custom_meta_from_element(item=item, el=first_el)
        elif first_el.tagName == DocLangToken.GROUP.value and self._is_empty_text_block(first_el):
            # The head of a located item without text of its own, before its nested lists and pictures.
            item.prov = item.prov or self._extract_provenance(doc=doc, el=first_el)
            self._apply_custom_meta_from_element(item=item, el=first_el)

    # ------------- Inline groups -------------
    @staticmethod
    def _merge_formatting_tag(nm: str, base: Formatting | None) -> Formatting:
        """Apply a formatting tag's own style onto (a copy of) the accumulated formatting."""
        formatting = base.model_copy(deep=True) if base is not None else Formatting()
        if nm == DocLangToken.BOLD.value:
            formatting.bold = True
        elif nm == DocLangToken.ITALIC.value:
            formatting.italic = True
        elif nm == DocLangToken.UNDERLINE.value:
            formatting.underline = True
        elif nm == DocLangToken.STRIKETHROUGH.value:
            formatting.strikethrough = True
        elif nm == DocLangToken.SUBSCRIPT.value:
            formatting.script = Script.SUB
        elif nm == DocLangToken.SUPERSCRIPT.value:
            formatting.script = Script.SUPER
        return formatting

    def _parse_inline_runs(
        self,
        *,
        doc: DoclingDocument,
        nodes: Sequence[Node],
        parent: NodeItem | None,
        formatting: Formatting | None,
        label: DocItemLabel = DocItemLabel.TEXT,
    ) -> None:
        """Add text runs for ``nodes``, carrying ``formatting`` and ``label`` through nested text-level tags."""
        # Comments and text nodes left empty by the whitespace rules separate nothing.
        runs = [n for n in nodes if isinstance(n, Element) or (isinstance(n, Text) and n.data)]
        skip_next = False
        for idx, node in enumerate(runs):
            if skip_next:
                skip_next = False
                continue
            if isinstance(node, Element):
                if node.tagName == DocLangToken.CHECKBOX.value:
                    next_text = self._plain_run_text(runs[idx + 1]) if idx + 1 < len(runs) else None
                    skip_next = next_text is not None
                    self._parse_checkbox(doc=doc, el=node, parent=parent, text=next_text or "", formatting=formatting)
                elif node.tagName == DocLangToken.CONTENT.value:
                    # <content> is the explicit whitespace-preserving text wrapper: it is a run,
                    # not a nested item, so it inherits the formatting accumulated on the way in.
                    # Dispatching it would drop that formatting (<bold><content>x </content></bold>
                    # would come back unformatted).
                    text_content = self._collect_text(node)
                    if text_content:
                        doc.add_text(
                            label=label,
                            text=text_content,
                            parent=parent,
                            formatting=formatting,
                            hyperlink=self._extract_hyperlink(node),
                        )
                elif node.tagName in _FORMATTING_TAGS:
                    # Accumulate this tag's style and keep descending, so e.g. <bold>a
                    # <italic>b</italic></bold> gives "a" bold and "b" bold+italic.
                    merged = self._merge_formatting_tag(node.tagName, formatting)
                    self._parse_inline_runs(
                        doc=doc, nodes=node.childNodes, parent=parent, formatting=merged, label=label
                    )
                elif node.tagName == DocLangToken.HANDWRITING.value:
                    self._parse_inline_runs(
                        doc=doc,
                        nodes=node.childNodes,
                        parent=parent,
                        formatting=formatting,
                        label=DocItemLabel.HANDWRITTEN_TEXT,
                    )
                elif node.tagName == DocLangToken.RTL.value:
                    # The model has no text direction: its runs are read as plain ones.
                    self._parse_inline_runs(
                        doc=doc, nodes=node.childNodes, parent=parent, formatting=formatting, label=label
                    )
                else:
                    self._dispatch_element(doc=doc, el=node, parent=parent)
            elif isinstance(node, Text):
                # Already read per the whitespace rules: a run owns its boundary space.
                text_content = node.data
                if text_content:
                    doc.add_text(
                        label=label,
                        text=text_content,
                        parent=parent,
                        formatting=formatting,
                        hyperlink=self._extract_hyperlink(cast(Element, node.parentNode)),
                    )

    def _parse_inline_group(
        self,
        *,
        doc: DoclingDocument,
        el: Element,
        parent: NodeItem | None,
        nodes: Sequence[Node] | None = None,
        formatting: Formatting | None = None,
    ) -> InlineGroup:
        """Parse <inline> elements into InlineGroup objects."""
        # Create the inline group
        inline_group = doc.add_inline_group(parent=parent)
        if nodes is None:
            self._source_recorder.bind_item(el, inline_group)

        my_nodes = nodes if nodes is not None else el.childNodes
        self._parse_inline_runs(doc=doc, nodes=my_nodes, parent=inline_group, formatting=formatting)
        return inline_group

    def _parse_mixed_text_like(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        """Parse a text-like element with mixed content (text + formatting runs)."""
        if el.tagName in _INLINE_HOST_LABELS and (
            el.tagName != DocLangToken.TEXT.value or self._extract_provenance(doc=doc, el=el)
        ):
            self._parse_inline_host(doc=doc, el=el, parent=parent, label=DocItemLabel(el.tagName))
            return
        # If the mixed-content element is itself a formatting tag (e.g. <bold> with a
        # leading text run before a nested <italic>), its own style must not be dropped.
        formatting = self._merge_formatting_tag(el.tagName, None) if el.tagName in _FORMATTING_TAGS else None
        node = self._parse_inline_group(doc=doc, el=el, parent=parent, formatting=formatting)
        if (content_layer := self._extract_layer(el=el)) is not None:
            # Runs carry no layer of their own; without this, furniture runs would leak into the body.
            for it, _ in doc.iterate_items(root=node, with_groups=True, included_content_layers=set(ContentLayer)):
                it.content_layer = content_layer

    def _parse_inline_host(
        self,
        *,
        doc: DoclingDocument,
        el: Element,
        parent: NodeItem | None,
        label: DocItemLabel,
    ) -> TextItem:
        """Parse a labeled text-like element with mixed content as an empty host item holding an InlineGroup.

        This is the shape the serializer writes back as ``<footnote>...runs...</footnote>``, so the host's
        label, provenance and layer survive the round trip.
        """
        prov_list = self._extract_provenance(doc=doc, el=el)
        content_layer = self._extract_layer(el=el)
        item = doc.add_text(
            label=label,
            text="",
            parent=parent,
            prov=(prov_list[0] if prov_list else None),
            content_layer=content_layer,
        )
        self._apply_initial_text_provenance(item, text="", prov_list=prov_list)
        self._parse_host_runs(doc=doc, el=el, item=item)
        self._apply_custom_meta_from_element(item=item, el=el)
        self._source_recorder.bind_item(el, item)
        return item

    def _parse_host_runs(self, *, doc: DoclingDocument, el: Element, item: TextItem) -> None:
        """Parse the body of ``el`` as the InlineGroup of its host item."""
        _, body_nodes = self._split_element_children_head_body(el)
        self._parse_inline_group(doc=doc, el=el, parent=item, nodes=body_nodes)
        if (content_layer := self._extract_layer(el=el)) is not None:
            # Inline runs inherit the host layer, including captions parsed directly.
            for node, _ in doc.iterate_items(root=item, with_groups=True, included_content_layers=set(ContentLayer)):
                node.content_layer = content_layer

    # ------------- Floating items (table / picture) -------------

    @staticmethod
    def _table_label_from_otsl_element(el: Element) -> DocItemLabel:
        """Resolve table label from ``<table>`` or ``<index>`` (v0.5: no ``class`` on ``<table>``)."""
        if el.tagName == DocLangToken.INDEX.value:
            return DocItemLabel.DOCUMENT_INDEX
        if el.tagName != DocLangToken.TABLE.value:
            raise ValueError(f"Expected table or index element, got '{el.tagName}'.")
        if el.getAttribute(DocLangAttributeKey.CLASS.value):
            raise ValueError("table element must not have a class attribute.")
        return DocItemLabel.TABLE

    def _parse_table(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        """Parse ``<table>``, ``<index>``, or a ``<group>`` wrapping them (with satellites)."""
        otsl_el: Element | None
        extra_captions: list[TextItem] = []
        footnotes: list[TextItem] = []
        if el.tagName in {DocLangToken.TABLE.value, DocLangToken.INDEX.value}:
            captions = self._extract_captions(doc=doc, el=el)
            otsl_el = el
            table_label = self._table_label_from_otsl_element(el)
        else:
            extra_captions, footnotes = self._extract_satellites(doc=doc, el=el)
            otsl_el = self._first_child(el, DocLangToken.TABLE.value) or self._first_child(el, DocLangToken.INDEX.value)
            captions = self._extract_captions(doc=doc, el=el)
            if not captions and otsl_el is not None:
                captions = self._extract_captions(doc=doc, el=otsl_el)
            if otsl_el is None:
                tbl = doc.add_table(data=TableData(), parent=parent)
                self._attach_satellites(item=tbl, captions=captions + extra_captions, footnotes=footnotes)
                return
            table_label = self._table_label_from_otsl_element(otsl_el)

        head_nodes, body_nodes = self._split_element_children_head_body(otsl_el)
        tbl_provs = self._provenance_from_location_nodes(doc=doc, nodes=head_nodes)
        content_layer = self._layer_from_nodes(head_nodes)
        thread_id = self._extract_thread_id_from_nodes(head_nodes)
        table_host = otsl_el.tagName
        if (
            thread_id
            and (existing := self._get_thread_item(thread_id, host=table_host)) is not None
            and isinstance(existing, TableItem)
        ):
            self._source_recorder.bind_item(otsl_el, existing)
            if existing.meta is None:  # each fragment repeats the meta of the table
                self._apply_meta_from_head_nodes(item=existing, head_nodes=head_nodes)
            row_offset, col_offset = _thread_table_merge_offset(existing, tbl_provs[0]) if tbl_provs else (0, 0)
            for prov in tbl_provs:
                existing.prov.append(prov)
            inner = self._nodes_to_xml(body_nodes)
            if inner.strip(_XML_WHITESPACE):
                tbl_content = _wrap(text=inner, wrap_tag=DocLangToken.TABLE.value)
                fragment_td = self._parse_otsl_table_content(
                    otsl_content=tbl_content,
                    doc=doc,
                    parent=existing,
                    row_offset=row_offset,
                    col_offset=col_offset,
                )
                self._source_recorder.bind_table_cells(
                    otsl_el,
                    body_nodes,
                    fragment_td,
                    existing.self_ref,
                    row_offset=row_offset,
                    col_offset=col_offset,
                )
                if existing.data is None:
                    existing.data = fragment_td
                else:
                    _merge_table_data(
                        base=existing.data,
                        fragment=fragment_td,
                        row_offset=row_offset,
                        col_offset=col_offset,
                    )
            return
        inner = self._nodes_to_xml(body_nodes)
        tbl = doc.add_table(
            data=TableData(),
            parent=parent,
            prov=(tbl_provs[0] if tbl_provs else None),
            content_layer=content_layer,
            label=table_label,
        )
        self._source_recorder.bind_item(otsl_el, tbl)
        tbl_content = _wrap(text=inner, wrap_tag=DocLangToken.TABLE.value)
        td = self._parse_otsl_table_content(otsl_content=tbl_content, doc=doc, parent=tbl)
        tbl.data = td
        self._source_recorder.bind_table_cells(otsl_el, body_nodes, td, tbl.self_ref)
        for p in tbl_provs[1:]:
            tbl.prov.append(p)
        if thread_id:
            self._register_thread(thread_id=thread_id, host=table_host, item=tbl)
        self._attach_satellites(item=tbl, captions=captions + extra_captions, footnotes=footnotes)
        self._apply_meta_from_head_nodes(item=tbl, head_nodes=head_nodes)

    def _parse_picture(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        """Parse ``<picture>`` or a ``<group>`` wrapping it (with satellites)."""
        picture_el: Element | None
        extra_captions: list[TextItem] = []
        footnotes: list[TextItem] = []
        if el.tagName == DocLangToken.PICTURE.value:
            captions = self._extract_captions(doc=doc, el=el)
            picture_el = el
        else:
            extra_captions, footnotes = self._extract_satellites(doc=doc, el=el)
            picture_el = self._first_child(el, DocLangToken.PICTURE.value)
            captions = self._extract_captions(doc=doc, el=el)
            if not captions and picture_el is not None:
                captions = self._extract_captions(doc=doc, el=picture_el)

        prov_list: list[ProvenanceItem] = []
        content_layer: ContentLayer | None = None
        if picture_el is not None:
            prov_list = self._extract_provenance(doc=doc, el=picture_el)
            content_layer = self._extract_layer(el=picture_el)

        pic = doc.add_picture(
            parent=parent,
            prov=(prov_list[0] if prov_list else None),
            content_layer=content_layer,
        )
        if picture_el is not None:
            self._source_recorder.bind_item(picture_el, pic)
        for p in prov_list[1:]:
            pic.prov.append(p)
        self._attach_satellites(item=pic, captions=captions + extra_captions, footnotes=footnotes)

        if picture_el is not None:
            if label_val := self._extract_label_value(el=picture_el):
                if class_name := _picture_classification_label_from_doclang(label_val):
                    if pic.meta is None:
                        pic.meta = PictureMeta()
                    pic.meta.classification = PictureClassificationMetaField(
                        predictions=[
                            PictureClassificationPrediction(
                                class_name=class_name,
                                confidence=1.0,
                            )
                        ]
                    )
            self._apply_custom_meta_from_element(item=pic, el=picture_el)
            self._parse_picture_body(doc=doc, picture_el=picture_el, pic=pic)

    def _parse_picture_body(self, *, doc: DoclingDocument, picture_el: Element, pic: PictureItem) -> None:
        """Parse v0.6 picture body.

        Layout after the element head:
        - Preamble: optional ``<src>``, then optional ``<tabular>`` (chart data only)
        - Content: any semantic elements (e.g. nested ``<table>``), as picture children
        """
        _, body_nodes = self._split_element_children_head_body(picture_el)
        idx = 0
        while idx < len(body_nodes):
            node = body_nodes[idx]
            if not isinstance(node, Element):
                idx += 1
                continue
            if node.tagName == DocLangToken.SRC.value:
                if self._media_root is not None:
                    uri = node.getAttribute(DocLangAttributeKey.URI.value)
                    if uri:
                        pic.image = self._image_ref_from_archive_uri(uri)
                idx += 1
                continue
            if node.tagName == DocLangToken.TABULAR.value:
                _, otsl_body_nodes = self._split_element_children_head_body(node)
                inner = self._nodes_to_xml(otsl_body_nodes)
                td = self._parse_otsl_table_content(_wrap(inner, DocLangToken.TABULAR.value))
                self._source_recorder.bind_table_cells(node, otsl_body_nodes, td, pic.self_ref)
                if pic.meta is None:
                    pic.meta = PictureMeta()
                pic.meta.tabular_chart = TabularChartMetaField(chart_data=td)
                idx += 1
                continue
            break

        for node in body_nodes[idx:]:
            if isinstance(node, Element):
                self._dispatch_element(doc=doc, el=node, parent=pic)

    def _parse_track(self, *, doc: DoclingDocument, el: Element, parent: NodeItem | None) -> None:
        """Parse ``<track>`` into a ``TrackItem`` with a cue item per frame and transcript turn."""
        captions = self._extract_captions(doc=doc, el=el)
        prov_list = self._extract_provenance(doc=doc, el=el)
        track = doc.add_track(
            parent=parent,
            prov=(prov_list[0] if prov_list else None),
            content_layer=self._extract_layer(el=el),
        )
        for prov in prov_list[1:]:
            track.prov.append(prov)
        self._attach_satellites(item=track, captions=captions, footnotes=[])
        self._source_recorder.bind_item(el, track)
        self._apply_custom_meta_from_element(item=track, el=el)

        _, body_nodes = self._split_element_children_head_body(el)
        block: list[Node] | None = None
        for node in body_nodes:
            if isinstance(node, Element) and node.tagName == DocLangToken.BDIV.value:
                if block is not None:
                    self._parse_track_cue_block(doc=doc, track=track, nodes=block)
                block = [node]
            elif block is not None:
                block.append(node)
            elif isinstance(node, Element) and node.tagName == DocLangToken.COVER.value:
                track.image = self._track_media_image(node)
        if block is not None:
            self._parse_track_cue_block(doc=doc, track=track, nodes=block)

    def _parse_track_cue_block(self, *, doc: DoclingDocument, track: TrackItem, nodes: list[Node]) -> None:
        """Parse one cue block (``<bdiv/>`` and what follows it) into cue items of the track."""
        runs: list[int] = []
        run: dict[str, int] = {}
        content: list[Node] = []

        def end_run() -> None:
            nonlocal run
            if run:
                runs.append(sum(_TIMESTAMP_UNIT_MSECS[k] * v for k, v in run.items()))
                run = {}

        for node in nodes[1:]:
            if not isinstance(node, Element | Text):
                continue  # comments and processing instructions do not count
            name = node.tagName if isinstance(node, Element) else None
            if not content and name in _TIMESTAMP_UNIT_MSECS:
                # <seconds> anchors a run: a later unit than it, or a new <seconds>, starts the next one
                if DocLangToken.SECONDS.value in run and name != DocLangToken.MSECS.value:
                    end_run()
                value = cast(Element, node).getAttribute(DocLangAttributeKey.VALUE.value) or "0"
                if not value.isdecimal():
                    warnings.warn(f"<track> cue block with an invalid <{name}> value {value!r}; skipped", stacklevel=2)
                    return
                run[name] = int(value)
            elif not content and not (isinstance(node, Text) and not node.data.strip()):
                end_run()
                content.append(node)
            elif content:
                content.append(node)
        end_run()
        timed = bool(runs)
        start = runs[0] if timed else 0
        end = runs[1] if len(runs) > 1 else start  # without an end time, the block is an instant
        if end < start:
            warnings.warn("<track> cue block ends before it starts; read as an instant", stacklevel=2)
            end = start

        def cue_source(voice: str | None) -> TrackSource:
            if timed:
                return TrackSource(start_time=start / 1000, end_time=end / 1000, voice=voice)
            return TrackSource(start_time=None, end_time=None, voice=voice)  # a cue block without timing

        voice: str | None = None
        turn: list[Node] = []
        bound: Element = cast(Element, nodes[0])
        in_turn = False  # a <voice> starts a turn, even one without text
        has_items = False

        def add_turn() -> None:
            nonlocal has_items
            if self._is_track_turn_virtual_text(turn):
                has_items = (
                    self._add_track_turn_virtual_text(
                        doc=doc, track=track, nodes=turn, source=cue_source(voice), bound=bound, force=in_turn
                    )
                    or has_items
                )
            else:
                self._add_track_turn_elements(doc=doc, track=track, nodes=turn, source=cue_source(voice))
                has_items = True

        for node in content:
            name = node.tagName if isinstance(node, Element) else None
            if name == DocLangToken.FRAME.value and not timed:
                warnings.warn(
                    "<frame> in a <track> cue block without a start time is not supported yet; skipped", stacklevel=2
                )
            elif name == DocLangToken.FRAME.value:
                frame_el = cast(Element, node)
                captions = self._extract_captions(doc=doc, el=frame_el)
                prov_list = self._extract_provenance(doc=doc, el=frame_el)
                frame = doc.add_picture(
                    parent=track,
                    image=self._track_media_image(frame_el),
                    prov=(prov_list[0] if prov_list else None),
                    content_layer=self._extract_layer(el=frame_el) or track.content_layer,
                    # a frame is the still at the start of its block
                    source=TrackSource(start_time=start / 1000, end_time=start / 1000),
                )
                frame.prov.extend(prov_list[1:])
                self._attach_satellites(item=frame, captions=captions, footnotes=[])
                self._apply_custom_meta_from_element(item=frame, el=frame_el)
                self._source_recorder.bind_item(frame_el, frame)
                has_items = True
            elif name in {DocLangToken.CHAPTER.value, DocLangToken.AUDIO.value}:
                warnings.warn(f"<{name}> in <track> is not supported yet; skipped", stacklevel=2)
            elif name == DocLangToken.VOICE.value:
                add_turn()
                voice = self._get_text(cast(Element, node)).strip() or None
                turn = []
                bound = cast(Element, node)
                in_turn = True
            else:
                turn.append(node)
        # a block without a turn or a frame keeps its time as an empty turn
        in_turn = in_turn or not has_items
        add_turn()

    def _is_track_turn_virtual_text(self, nodes: Sequence[Node]) -> bool:
        """Whether the content of a transcript turn is a virtual ``<text>``, as in a list item.

        A turn without content counts as an empty virtual ``<text>``.
        """
        return self._first_non_whitespace_node(nodes) is None or self._is_list_item_virtual_text(nodes)

    def _add_track_turn_virtual_text(
        self,
        *,
        doc: DoclingDocument,
        track: TrackItem,
        nodes: Sequence[Node],
        source: TrackSource,
        bound: Element,
        force: bool,
    ) -> bool:
        """Add the virtual ``<text>`` of a turn as a cue, then the semantic elements the turn holds.

        DocLang lets a turn mix text and semantic elements, e.g. ``see this <picture/>``: its text and
        each element are cues of their own, with the source of the turn, in the order of the turn. The
        element head of the turn gives the location of its text.

        Return whether a cue was added: an empty turn is kept only when ``force`` is set, or when it has
        an element head with a location.
        """
        head: list[Node] = []
        for node in nodes:
            if isinstance(node, Element) and self._is_element_head_tag(node):
                head.append(node)
            elif not (isinstance(node, Text) and not node.data.strip(_XML_WHITESPACE)):
                break
        prov_list = self._provenance_from_location_nodes(doc=doc, nodes=head)
        cues = 0
        bound_text = False
        for segment in self._track_turn_segments(self._content_nodes_after_list_item_head(nodes)):
            if isinstance(segment, Element):
                self._add_track_turn_element(doc=doc, track=track, el=segment, source=source)
                cues += 1
                continue
            if not (text := self._track_turn_text(segment)):
                continue
            item = self._add_track_text_cue(doc=doc, track=track, text=text, source=source, prov_list=prov_list)
            if not bound_text:
                self._source_recorder.bind_item(bound, item)
                bound_text = True
            prov_list = []
            cues += 1
        if not cues and (force or head):
            # an empty turn keeps its time, and the location of its element head, as an empty cue
            item = self._add_track_text_cue(doc=doc, track=track, text="", source=source, prov_list=prov_list)
            self._source_recorder.bind_item(bound, item)
            cues += 1
        return bool(cues)

    def _track_turn_segments(self, nodes: Sequence[Node]) -> list[list[Node] | Element]:
        """Split the body of a turn into its text segments and the semantic elements between them.

        A text segment holds what a virtual ``<text>`` may hold: raw text, ``<content>``, inline
        formatting and the elements inline in it, such as ``<formula>``. Any other element, such as
        ``<text>``, ``<list>``, ``<picture>`` or ``<table>``, is a block of its own, as in a list item.
        """
        segments: list[list[Node] | Element] = []
        text: list[Node] = []
        for node in nodes:
            if _is_virtual_text_part(node):
                text.append(node)
            elif isinstance(node, Element):
                if text:
                    segments.append(text)
                    text = []
                segments.append(node)
        if text:
            segments.append(text)
        return segments

    def _add_track_text_cue(
        self,
        *,
        doc: DoclingDocument,
        track: TrackItem,
        text: str,
        source: TrackSource,
        prov_list: list[ProvenanceItem],
    ) -> TextItem:
        """Add the text of a turn as a cue of the track, with the location of the turn's element head."""
        item = doc.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            parent=track,
            prov=(prov_list[0] if prov_list else None),
            content_layer=track.content_layer,
            source=source,
        )
        item.prov.extend(prov_list[1:])
        return item

    def _add_track_turn_elements(
        self, *, doc: DoclingDocument, track: TrackItem, nodes: Sequence[Node], source: TrackSource
    ) -> None:
        """Add the semantic elements of a turn as cues of the track, each with the source of the turn.

        A group has no source, so the members of a group (e.g. the items of a list) carry it.
        An element without a layer of its own takes the layer of the track.
        """
        for node in nodes:
            if isinstance(node, Element):
                self._add_track_turn_element(doc=doc, track=track, el=node, source=source)

    def _add_track_turn_element(
        self, *, doc: DoclingDocument, track: TrackItem, el: Element, source: TrackSource
    ) -> None:
        """Add one semantic element of a turn as a cue of the track, with the source of the turn."""
        first = len(track.children)
        self._dispatch_element(doc=doc, el=el, parent=track)
        inherit_layer = self._extract_layer(el=el) is None
        for ref in track.children[first:]:
            self._set_track_turn_source(
                item=ref.resolve(doc), doc=doc, source=source, layer=track.content_layer if inherit_layer else None
            )

    def _set_track_turn_source(
        self, *, item: NodeItem, doc: DoclingDocument, source: TrackSource, layer: ContentLayer | None
    ) -> None:
        """Give an item of a turn the source of the turn (through groups, to their members) and a layer."""
        if layer is not None:
            for node, _ in doc.iterate_items(
                root=item, with_groups=True, traverse_pictures=True, included_content_layers=set(ContentLayer)
            ):
                node.content_layer = layer
        if isinstance(item, DocItem):
            item.source = [source]
        elif isinstance(item, GroupItem):
            for ref in item.children:
                self._set_track_turn_source(item=ref.resolve(doc), doc=doc, source=source, layer=None)

    def _track_turn_text(self, nodes: list[Node]) -> str:
        """Return the text of a transcript turn: whitespace collapsed, except inside ``<content>``."""
        segments: list[tuple[str, bool]] = []  # (text, preserved)
        for node in nodes:
            if isinstance(node, Text):
                segments.append((re.sub(r"\s+", " ", node.data), False))
            elif isinstance(node, Element):
                preserved = node.tagName == DocLangToken.CONTENT.value
                segments.append((self._get_text(node), preserved))
        # strip the edges, but not into preserved text
        for order in (range(len(segments)), range(len(segments) - 1, -1, -1)):
            for i in order:
                text, preserved = segments[i]
                if preserved:
                    break
                text = text.lstrip() if order.step == 1 else text.rstrip()
                segments[i] = (text, preserved)
                if text:
                    break
        return "".join(text for text, _ in segments)

    def _track_media_image(self, el: Element) -> ImageRef | None:
        """Return the image of a ``<cover>`` or ``<frame>``, restored like the image of a picture."""
        if self._media_root is None:
            return None
        src = self._first_child(el, DocLangToken.SRC.value)
        if src is None or not (uri := src.getAttribute(DocLangAttributeKey.URI.value)):
            return None
        return self._image_ref_from_archive_uri(uri)

    def _image_ref_from_archive_uri(self, uri: str) -> ImageRef:
        """Restore a picture ``<src uri=\"...\"/>`` from a DocLang archive package."""
        import mimetypes

        if self._media_root is None:
            raise ValueError("Archive media root is not set")

        uri = uri.strip()
        if not uri:
            raise ValueError("Empty image URI in archive markup")

        if uri.startswith("data:"):
            embedded = ImageRef(
                mimetype="image/png",
                dpi=72,
                size=Size(width=1, height=1),
                uri=AnyUrl(uri),
            )
            pil = embedded.pil_image
            if pil is None:
                raise ValueError("Could not decode embedded archive image URI")
            return ImageRef.from_pil(pil, dpi=embedded.dpi)

        if "://" in uri:
            raise ValueError(f"Unsupported archive image URI scheme: {uri!r}")

        resolved = resolve_archive_path(self._media_root, uri)
        if not resolved.is_file():
            raise ValueError(f"Archive asset not found: {uri!r}")

        _ensure_within_size_limit(
            resolved,
            max_size=settings.max_image_decoded_size,
            label="Archive asset image",
        )
        with PILImage.open(resolved) as pil:
            pil_copy = pil.copy()
        mimetype = mimetypes.guess_type(resolved.name)[0] or "image/png"
        image_ref = ImageRef(
            mimetype=mimetype,
            dpi=72,
            size=Size(width=pil_copy.width, height=pil_copy.height),
            uri=resolved,
        )
        # cache the validated image: re-reading the local path later is gated by settings
        image_ref._pil = pil_copy
        return image_ref

    def _apply_custom_meta_from_element(self, *, item: NodeItem, el: Element) -> None:
        """Restore item meta from element-head property elements."""
        head_nodes, _ = self._split_element_children_head_body(el)
        self._apply_meta_from_head_nodes(item=item, head_nodes=head_nodes)

    def _ensure_item_meta(self, item: DocItem) -> BaseMeta:
        """Return ``item.meta``, creating the appropriate meta model when absent."""
        if item.meta is None:
            if isinstance(item, PictureItem):
                item.meta = PictureMeta()
            elif isinstance(item, FloatingItem):
                item.meta = FloatingMeta()
            else:
                item.meta = BaseMeta()
        return item.meta

    @staticmethod
    def _split_namespace_field_tag(tag: str) -> tuple[str, str] | None:
        """Parse a ``namespace__field`` custom-vocabulary tag."""
        if MetaUtils._META_FIELD_NAMESPACE_DELIMITER not in tag:
            return None
        namespace, name = tag.split(MetaUtils._META_FIELD_NAMESPACE_DELIMITER, maxsplit=1)
        if namespace and name:
            return namespace, name
        return None

    def _custom_field_value(self, el: Element) -> Any:
        """Read a custom field element: its text, or a dict of child tag -> value.

        A tag that occurs once in the element maps to its value, a repeated tag to a list of values.
        """
        children = [c for c in el.childNodes if isinstance(c, Element) and c.tagName != DocLangToken.CONTENT.value]
        if not children:
            return self._get_text(el)
        grouped: dict[str, list[Any]] = {}
        for child in children:
            grouped.setdefault(child.tagName, []).append(self._custom_field_value(child))
        return {tag: vals[0] if len(vals) == 1 else vals for tag, vals in grouped.items()}

    def _apply_custom_meta_field_element(self, *, item: DocItem, field_el: Element) -> None:
        """Map one ``<custom>`` child element onto ``item.meta``."""
        tag = field_el.tagName
        value = self._get_text(field_el)
        meta = self._ensure_item_meta(item)

        if tag == _DOCLANG_META_TAG_SUMMARY:
            if text := value:
                meta.summary = SummaryMetaField(text=text)
        elif tag == _DOCLANG_META_TAG_DESCRIPTION:
            if text := value:
                meta.description = DescriptionMetaField(text=text)
        elif tag == _DOCLANG_META_TAG_SMILES:
            if isinstance(item, PictureItem) and (smi := value):
                picture_meta = cast(PictureMeta, self._ensure_item_meta(item))
                picture_meta.molecule = MoleculeMetaField(smi=smi)
        elif parsed := self._split_namespace_field_tag(tag):
            namespace, name = parsed
            field_value = self._custom_field_value(field_el)
            key = MetaUtils.create_meta_field_name(namespace=namespace, name=name)
            if (existing := meta.get_custom_part().get(key)) is not None:
                # repeated top-level tag: collect the values in a list
                field_value = [*existing, field_value] if isinstance(existing, list) else [existing, field_value]
            meta.set_custom_field(namespace=namespace, name=name, value=field_value)

    def _apply_meta_from_head_nodes(self, *, item: NodeItem, head_nodes: Sequence[Node]) -> None:
        """Restore item meta from element-head property elements."""
        if not isinstance(item, DocItem):
            return
        for node in head_nodes:
            if not isinstance(node, Element):
                continue
            tag = node.tagName
            if tag == DocLangToken.DESCRIPTION.value:
                if isinstance(item, FloatingItem) and (text := self._get_text(node)):
                    meta = cast(FloatingMeta, self._ensure_item_meta(item))
                    meta.description = DescriptionMetaField(text=text)
            elif tag == DocLangToken.SUMMARY.value:
                if text := self._get_text(node):
                    self._ensure_item_meta(item).summary = SummaryMetaField(text=text)
            elif tag == DocLangToken.CUSTOM.value:
                for child in node.childNodes:
                    if isinstance(child, Element):
                        self._apply_custom_meta_field_element(item=item, field_el=child)

    # ------------- Helpers -------------
    def _extract_captions(self, *, doc: DoclingDocument, el: Element) -> list[TextItem]:
        """Extract the captions from an element head or from a ``<group>`` wrapper around a float."""
        captions: list[TextItem] = []
        for node in el.childNodes:
            if (
                isinstance(node, Element)
                and node.tagName == DocLangToken.CAPTION.value
                and (caption := self._extract_caption(doc=doc, cap_el=node)) is not None
            ):
                captions.append(caption)
        return captions

    def _extract_caption(self, *, doc: DoclingDocument, cap_el: Element) -> TextItem | None:
        """Extract a caption from a ``<caption>`` element."""
        text = self._get_text(cap_el)
        if not text:
            return None
        if self._get_children_simple_text_block(cap_el) is None:
            return self._parse_inline_host(doc=doc, el=cap_el, parent=None, label=DocItemLabel.CAPTION)
        prov_list = self._extract_provenance(doc=doc, el=cap_el)
        item = doc.add_text(
            label=DocItemLabel.CAPTION,
            text=text,
            prov=(prov_list[0] if prov_list else None),
            content_layer=self._extract_layer(el=cap_el),
            hyperlink=self._extract_hyperlink(cap_el),
        )
        for p in prov_list[1:]:
            item.prov.append(p)
        self._source_recorder.bind_item(cap_el, item)
        return item

    def _float_group_host(self, el: Element) -> Element | None:
        """Return the host of a float group, or ``None`` if ``el`` is not one.

        DocLang has no dedicated construct for a float's footnotes yet, so by convention
        they are emitted as ``<footnote>`` siblings of the host inside an unnamed
        ``<group>``. ``<text>`` siblings are read as extra captions, as emitted before
        DocLang 0.8 allowed several captions in the element head. Such a group wraps exactly one
        ``<picture>``, ``<table>``, ``<index>`` or ``<code>`` and nothing but satellites
        besides it.
        """
        host_tags = {
            DocLangToken.PICTURE.value,
            DocLangToken.TABLE.value,
            DocLangToken.INDEX.value,
            DocLangToken.CODE.value,
        }
        satellite_tags = {DocLangToken.TEXT.value, DocLangToken.FOOTNOTE.value, DocLangToken.CAPTION.value}
        hosts: list[Element] = []
        for node in el.childNodes:
            if not isinstance(node, Element):
                continue
            if node.tagName in host_tags:
                hosts.append(node)
            elif node.tagName not in satellite_tags:
                return None
        return hosts[0] if len(hosts) == 1 else None

    def _extract_satellites(self, *, doc: DoclingDocument, el: Element) -> tuple[list[TextItem], list[TextItem]]:
        """Extract the satellites of a float group: ``<text>`` as captions, ``<footnote>`` as footnotes."""
        labels = {
            DocLangToken.TEXT.value: DocItemLabel.CAPTION,
            DocLangToken.FOOTNOTE.value: DocItemLabel.FOOTNOTE,
        }
        captions: list[TextItem] = []
        footnotes: list[TextItem] = []
        for node in el.childNodes:
            if isinstance(node, Element) and (label := labels.get(node.tagName)) is not None:
                inline_tags = _FORMATTING_TAGS | {
                    DocLangToken.BR.value,
                    DocLangToken.CONTENT.value,
                    DocLangToken.RTL.value,
                }
                nested = [
                    n
                    for n in node.childNodes
                    if isinstance(n, Element) and not self._is_element_head_tag(n) and n.tagName not in inline_tags
                ]
                if nested:
                    # nested content (e.g. a field region): a host item whose body is parsed like any container's
                    item = self._parse_container_host(doc=doc, el=node, label=label)
                    (captions if label == DocItemLabel.CAPTION else footnotes).append(item)
                    continue
                text = self._get_text(node)
                if text:
                    prov_list = self._extract_provenance(doc=doc, el=node)
                    item = doc.add_text(
                        label=label,
                        text=text,
                        prov=(prov_list[0] if prov_list else None),
                    )
                    for p in prov_list[1:]:
                        item.prov.append(p)
                    self._source_recorder.bind_item(node, item)
                    (captions if label == DocItemLabel.CAPTION else footnotes).append(item)
        return captions, footnotes

    def _parse_container_host(self, *, doc: DoclingDocument, el: Element, label: DocItemLabel) -> TextItem:
        """Parse a text-like element holding block content as a host item with that content nested under it."""
        prov_list = self._extract_provenance(doc=doc, el=el)
        item = doc.add_text(
            label=label,
            text="",
            prov=(prov_list[0] if prov_list else None),
            content_layer=self._extract_layer(el=el),
        )
        self._apply_initial_text_provenance(item, text="", prov_list=prov_list)
        _, body_nodes = self._split_element_children_head_body(el)
        self._dispatch_body_nodes(doc=doc, body_nodes=body_nodes, parent=item)
        self._source_recorder.bind_item(el, item)
        return item

    def _parse_code_group(
        self, *, doc: DoclingDocument, el: Element, code_el: Element, parent: NodeItem | None
    ) -> None:
        """Parse a ``<group>`` wrapping a ``<code>`` with its satellites."""
        extra_captions, footnotes = self._extract_satellites(doc=doc, el=el)
        num_texts = len(doc.texts)
        self._parse_text_like(doc=doc, el=code_el, parent=parent)
        if (code := next((t for t in doc.texts[num_texts:] if isinstance(t, CodeItem)), None)) is not None:
            self._attach_satellites(item=code, captions=extra_captions, footnotes=footnotes)

    @staticmethod
    def _attach_satellites(*, item: FloatingItem, captions: list[TextItem], footnotes: list[TextItem]) -> None:
        for cap in captions:
            item.captions.append(cap.get_ref())
        for ftn in footnotes:
            item.footnotes.append(ftn.get_ref())

    def _first_child(self, el: Element, tag_name: str) -> Element | None:
        for node in el.childNodes:
            if isinstance(node, Element) and node.tagName == tag_name:
                return node
        return None

    def _inner_xml(self, el: Element, exclude_tags: set[str] | None = None) -> str:
        """Extract inner XML content, optionally excluding specific element tags.

        Args:
            el: The element to extract content from
            exclude_tags: Optional set of tag names to exclude from the output
        """
        parts: list[str] = []
        exclude_tags = exclude_tags or set()
        for node in el.childNodes:
            if isinstance(node, Text):
                parts.append(node.data)
            elif isinstance(node, Element):
                if node.tagName == DocLangToken.CONTENT.value:
                    res = self._inner_xml(node, exclude_tags=exclude_tags)
                    parts.append(res)
                elif node.tagName not in exclude_tags:
                    parts.append(node.toxml())
        return "".join(parts)

    def _layer_from_nodes(self, nodes: Sequence[Node]) -> ContentLayer | None:
        r"""Extract content layer from ``<layer value=\"...\"/>`` in element head nodes."""
        for node in nodes:
            if isinstance(node, Element) and node.tagName == DocLangToken.LAYER.value:
                if layer_value := node.getAttribute(DocLangAttributeKey.VALUE.value):
                    try:
                        return ContentLayer(layer_value)
                    except ValueError:
                        pass
        return None

    def _label_value_from_nodes(self, nodes: Sequence[Node]) -> str | None:
        r"""Extract ``<label value=\"...\"/>`` from element head nodes."""
        for node in nodes:
            if isinstance(node, Element) and node.tagName == DocLangToken.LABEL.value:
                if label_val := node.getAttribute(DocLangAttributeKey.VALUE.value):
                    return label_val
        return None

    # --------- OTSL table parsing (inlined) ---------
    _OTSL_STRUCTURAL_TAGS: ClassVar[frozenset[str]] = frozenset(
        {
            DocLangToken.FCEL.value,
            DocLangToken.ECEL.value,
            DocLangToken.LCEL.value,
            DocLangToken.UCEL.value,
            DocLangToken.XCEL.value,
            DocLangToken.NL.value,
            DocLangToken.CHED.value,
            DocLangToken.RHED.value,
            DocLangToken.SROW.value,
            DocLangToken.CORN.value,
        }
    )

    def _bbox_from_location_elements(self, *, doc: DoclingDocument, locations: list[Element]) -> BoundingBox | None:
        """Build a TOPLEFT bbox from four location elements."""
        if len(locations) != 4:
            return None
        values: list[int] = []
        res_for_group: int | None = None
        for loc_el in locations:
            if loc_el.tagName != DocLangToken.LOCATION.value:
                return None
            try:
                v = int(loc_el.getAttribute(DocLangAttributeKey.VALUE.value) or "0")
            except Exception:
                v = 0
            try:
                r = int(loc_el.getAttribute(DocLangAttributeKey.RESOLUTION.value) or str(self._default_resolution))
            except Exception:
                r = self._default_resolution
            values.append(v)
            res_for_group = r
        self._ensure_page_exists(
            doc=doc,
            page_no=self._page_no,
            resolution=res_for_group or self._default_resolution,
        )
        l = float(min(values[0], values[2]))
        t = float(min(values[1], values[3]))
        rgt = float(max(values[0], values[2]))
        btm = float(max(values[1], values[3]))
        return BoundingBox.from_tuple((l, t, rgt, btm), origin=CoordOrigin.TOPLEFT)

    def _consume_leading_location_fragments(
        self,
        *,
        doc: DoclingDocument | None,
        texts: list[Text | Element],
        start: int,
    ) -> tuple[int, BoundingBox | None]:
        """Consume a leading quartet of location elements; return next index and bbox."""
        locations: list[Element] = []
        idx = start
        while idx < len(texts):
            item = texts[idx]
            if not isinstance(item, Element) or item.tagName != DocLangToken.LOCATION.value:
                break
            locations.append(item)
            idx += 1
            if len(locations) == 4:
                bbox = self._bbox_from_location_elements(doc=doc, locations=locations) if doc is not None else None
                return idx, bbox
        return start, None

    def _otsl_structural_token(self, item: Text | Element) -> str | None:
        if isinstance(item, Element) and item.tagName in self._OTSL_STRUCTURAL_TAGS:
            return f"<{item.tagName}/>"
        return None

    def _consume_otsl_cell_body_parts(
        self, texts: list[Text | Element], start: int
    ) -> tuple[int, list[Text | Element]]:
        """Collect OTSL cell body fragments until the next structural token."""
        parts: list[Text | Element] = []
        idx = start
        while idx < len(texts) and self._otsl_structural_token(texts[idx]) is None:
            parts.append(texts[idx])
            idx += 1
        return idx, parts

    def _otsl_extract_tokens_and_text(self, s: str) -> tuple[list[str], list[Text | Element]]:
        """Extract OTSL structural tokens and interleaved text.

        Strips the outer wrapper and preserves OTSL body content including per-cell
        ``<location>`` tokens. Handles nested XML elements (like
        ``<text><italic>...</italic></text>``) by keeping them as single units.
        """
        tokens: list[str] = []
        parts: list[Text | Element] = []

        otsl_el = self._parse_xml_string(s)

        otsl_tokens = {
            DocLangToken.FCEL.value,
            DocLangToken.ECEL.value,
            DocLangToken.LCEL.value,
            DocLangToken.UCEL.value,
            DocLangToken.XCEL.value,
            DocLangToken.NL.value,
            DocLangToken.CHED.value,
            DocLangToken.RHED.value,
            DocLangToken.SROW.value,
            DocLangToken.CORN.value,
        }

        for node in otsl_el.childNodes:
            if isinstance(node, Text):
                # Already read per the whitespace rules; unwrapped <content> stays literal.
                if node.data:
                    parts.append(node)
            elif isinstance(node, Element):
                tag_name = node.tagName
                if tag_name in otsl_tokens:
                    token_str = f"<{tag_name}/>"
                    tokens.append(token_str)
                parts.append(node)

        return tokens, parts

    def _otsl_parse_texts(
        self,
        texts: list[Text | Element],
        tokens: list[str],
        doc: Optional["DoclingDocument"] = None,
        parent: NodeItem | None = None,
        row_offset: int = 0,
        col_offset: int = 0,
    ) -> tuple[list[TableCell], list[list[str]]]:
        """Parse OTSL interleaved texts+tokens into TableCell list and row tokens."""
        # Token strings used in the stream (normalized to <name>)

        fcel = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.FCEL)
        ecel = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.ECEL)
        lcel = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.LCEL)
        ucel = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.UCEL)
        xcel = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.XCEL)
        nl = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.NL)
        ched = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.CHED)
        rhed = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.RHED)
        srow = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.SROW)
        corn = DocLangVocabulary._create_selfclosing_token(token=DocLangToken.CORN)

        # Clean tokens to only structural OTSL markers
        clean_tokens: list[str] = []
        for token in tokens:
            if token in [ecel, fcel, lcel, ucel, xcel, nl, ched, rhed, srow, corn]:
                clean_tokens.append(token)
        tokens = clean_tokens

        # Split into rows by NL markers while keeping segments
        split_row_tokens = [list(group) for is_sep, group in groupby(tokens, key=lambda z: z == nl) if not is_sep]

        table_cells: list[TableCell] = []
        r_idx = 0
        c_idx = 0

        def count_right(rows: list[list[str]], c: int, r: int, which: list[str]) -> int:
            span = 0
            j = c
            while j < len(rows[r]) and rows[r][j] in which:
                j += 1
                span += 1
            return span

        def count_down(rows: list[list[str]], c: int, r: int, which: list[str]) -> int:
            span = 0
            i = r
            while i < len(rows) and c < len(rows[i]) and rows[i][c] in which:
                i += 1
                span += 1
            return span

        origin_tokens = [fcel, ecel, ched, rhed, srow, corn]
        continuation_origin_tokens = [lcel, ucel, xcel]

        for i, item in enumerate(texts):
            t = self._otsl_structural_token(item)
            cell_text = ""
            if t in origin_tokens + continuation_origin_tokens:
                row_span = 1
                col_span = 1
                cell_bbox: BoundingBox | None = None
                content_idx = i + 1
                cell_parts: list[Text | Element] = []
                if t != ecel and content_idx < len(texts):
                    content_idx, cell_bbox = self._consume_leading_location_fragments(
                        doc=doc,
                        texts=texts,
                        start=content_idx,
                    )
                    content_idx, cell_parts = self._consume_otsl_cell_body_parts(texts, content_idx)
                    cell_text = "".join(
                        part.data if isinstance(part, Text) else self._collect_text(part) for part in cell_parts
                    )

                is_continuation_origin = t in continuation_origin_tokens
                if is_continuation_origin and not cell_text.strip(_XML_WHITESPACE) and not cell_parts:
                    pass
                else:
                    next_right = self._otsl_structural_token(texts[content_idx]) if content_idx < len(texts) else None
                    next_bottom = (
                        split_row_tokens[r_idx + 1][c_idx]
                        if (r_idx + 1) < len(split_row_tokens) and c_idx < len(split_row_tokens[r_idx + 1])
                        else ""
                    )

                    if next_right in [lcel, xcel]:
                        col_span += count_right(split_row_tokens, c_idx + 1, r_idx, [lcel, xcel])
                    if next_bottom in [ucel, xcel]:
                        row_span += count_down(split_row_tokens, c_idx, r_idx + 1, [ucel, xcel])

                    element_parts = [part for part in cell_parts if isinstance(part, Element)]
                    cell_added = False
                    if element_parts and doc is not None and parent is not None:
                        cell_group: GroupItem | InlineGroup
                        with self._source_recorder.suspend():
                            if _is_virtual_text(cell_parts):
                                cell_group = doc.add_inline_group(parent=parent)
                                self._parse_inline_runs(doc=doc, nodes=cell_parts, parent=cell_group, formatting=None)
                            else:
                                cell_group = doc.add_group(parent=parent, label=GroupLabel.UNSPECIFIED)
                                for part in element_parts:
                                    self._dispatch_element(doc=doc, el=part, parent=cell_group)
                        table_cells.append(
                            RichTableCell(
                                text=cell_text,
                                row_span=row_span,
                                col_span=col_span,
                                start_row_offset_idx=r_idx + row_offset,
                                end_row_offset_idx=r_idx + row_span + row_offset,
                                start_col_offset_idx=c_idx + col_offset,
                                end_col_offset_idx=c_idx + col_span + col_offset,
                                ref=cell_group.get_ref(),
                                column_header=t in [ched, corn],
                                row_header=t in [rhed, corn],
                                row_section=t == srow,
                                bbox=cell_bbox,
                            )
                        )
                        cell_added = True

                    if not cell_added:
                        table_cells.append(
                            TableCell(
                                text=cell_text,
                                row_span=row_span,
                                col_span=col_span,
                                start_row_offset_idx=r_idx + row_offset,
                                end_row_offset_idx=r_idx + row_span + row_offset,
                                start_col_offset_idx=c_idx + col_offset,
                                end_col_offset_idx=c_idx + col_span + col_offset,
                                column_header=t in [ched, corn],
                                row_header=t in [rhed, corn],
                                row_section=t == srow,
                                bbox=cell_bbox,
                            )
                        )

            if t in origin_tokens + continuation_origin_tokens:
                c_idx += 1
            if t == nl:
                r_idx += 1
                c_idx = 0

        return table_cells, split_row_tokens

    def _parse_otsl_table_content(
        self,
        otsl_content: str,
        doc: Optional["DoclingDocument"] = None,
        parent: NodeItem | None = None,
        row_offset: int = 0,
        col_offset: int = 0,
    ) -> TableData:
        """Parse OTSL content into TableData (inlined from utils)."""
        tokens, mixed = self._otsl_extract_tokens_and_text(otsl_content)
        table_cells, split_rows = self._otsl_parse_texts(
            mixed,
            tokens,
            doc=doc,
            parent=parent,
            row_offset=row_offset,
            col_offset=col_offset,
        )
        return TableData(
            num_rows=len(split_rows),
            num_cols=(max(len(r) for r in split_rows) if split_rows else 0),
            table_cells=table_cells,
        )

    def _extract_text_with_formatting(self, el: Element, *, trim: bool = True) -> tuple[str, Formatting | None]:
        """Extract text content and formatting from an element.

        If the element contains a single formatting child (bold, italic, etc.),
        recursively extract the text and build up the Formatting object.

        Args:
            el: the element to extract from.
            trim: trim the outer boundary. True for a block-level host, False when ``el`` is a
                run inside an inline group, whose edge whitespace is significant.

        Returns:
            Tuple of (text_content, formatting_object or None)
        """
        # Body child elements only -- element-head tags carry metadata, not text.
        child_elements = [
            node for node in el.childNodes if isinstance(node, Element) and not self._is_element_head_tag(node)
        ]

        # Check if we have a single child that is a formatting tag
        if len(child_elements) == 1:
            child = child_elements[0]
            tag_name = child.tagName

            # Mapping of format tags to Formatting attributes
            format_tags = {
                DocLangToken.BOLD,
                DocLangToken.ITALIC,
                DocLangToken.STRIKETHROUGH,
                DocLangToken.UNDERLINE,
                DocLangToken.SUPERSCRIPT,
                DocLangToken.SUBSCRIPT,
                DocLangToken.RTL,
            }

            # Text beside the child is not formatted, so that the child can't stand for the whole element.
            if tag_name in format_tags and not any(isinstance(node, Text) and node.data for node in el.childNodes):
                # Recursively extract text and formatting from the child
                text, child_formatting = self._extract_text_with_formatting(child, trim=trim)

                # Build up the formatting object
                if child_formatting is None:
                    child_formatting = Formatting()

                # Apply the current formatting tag
                if tag_name == DocLangToken.BOLD.value:
                    child_formatting.bold = True
                elif tag_name == DocLangToken.ITALIC.value:
                    child_formatting.italic = True
                elif tag_name == DocLangToken.STRIKETHROUGH.value:
                    child_formatting.strikethrough = True
                elif tag_name == DocLangToken.UNDERLINE.value:
                    child_formatting.underline = True
                elif tag_name == DocLangToken.SUPERSCRIPT.value:
                    child_formatting.script = Script.SUPER
                elif tag_name == DocLangToken.SUBSCRIPT.value:
                    child_formatting.script = Script.SUB

                return text, child_formatting

        # No formatting found, just extract plain text.
        return (self._trimmed_text(el) if trim else self._collect_text(el)), None

    def _get_text(self, el: Element) -> str:
        """Extract the text of a block-level element, trimming the block boundary only."""
        return self._trimmed_text(el)

    def _collect_text(self, el: Element) -> str:
        """Concatenate descendant text verbatim, per the inline whitespace contract.

        Fragments are joined faithfully -- stripping each one is what collapsed
        `Advanced <bold>Topics</bold>` into `AdvancedTopics`.
        """
        return "".join(text for text, _ in self._collect_fragments(el))

    def _trimmed_text(self, el: Element) -> str:
        """Concatenate descendant text, trimming the outer block boundary only.

        Whitespace delivered through ``<content>`` is protected: that tag is the format's
        explicit "this whitespace is significant" marker, so a block edge never strips it.
        Same shape as docling's ``_normalize_odf_text_runs``.
        """
        frags = self._collect_fragments(el)
        for idx, strip in ((0, str.lstrip), (-1, str.rstrip)):
            while frags and not frags[idx][1]:
                if trimmed := strip(frags[idx][0], _XML_WHITESPACE):
                    frags[idx] = (trimmed, False)
                    break
                frags.pop(idx)
        return "".join(text for text, _ in frags)

    def _collect_fragments(self, el: Element) -> list[tuple[str, bool]]:
        """Return ``(text, protected)`` fragments; protected text came from ``<content>``."""
        out: list[tuple[str, bool]] = []
        for node in el.childNodes:
            if isinstance(node, Text):
                if el.tagName == DocLangToken.CONTENT.value:
                    # `<content>` is the lossless whitespace channel: take it verbatim.
                    out.append((node.data, True))
                else:
                    out.append((node.data, False))
            elif isinstance(node, Element):
                # Element-head children (<caption>, <description>, <summary>, <custom>, ...) are
                # metadata; they are modelled in item.meta and must not bleed into body text.
                if self._is_element_head_tag(node):
                    continue
                if node.tagName == DocLangToken.BR.value:
                    out.append(("\n", False))
                else:
                    out.extend(self._collect_fragments(node))
        return out

    # --------- Location helpers ---------
    def _ensure_page_exists(self, *, doc: DoclingDocument, page_no: int, resolution: int | None = None) -> None:
        # If the page already exists, do nothing. A per-<location> resolution attribute
        # (rare/legacy) forces a square page; otherwise use the document default size,
        # which honours a non-square <default_resolution>.
        if page_no in doc.pages:
            return
        if resolution is not None:
            size = Size(width=resolution, height=resolution)
        else:
            size = Size(width=self._default_page_width, height=self._default_page_height)
        doc.add_page(page_no=page_no, size=size)

    def _apply_default_resolution(self, root: Element) -> None:
        """Read <default_resolution width height/> so pages use the declared coordinate space."""
        elems = root.getElementsByTagName("default_resolution")
        if not elems:
            return
        el = cast(Element, elems[0])
        try:
            width = int(el.getAttribute("width") or 0)
            height = int(el.getAttribute("height") or 0)
        except ValueError:
            return
        if width > 0:
            self._default_page_width = width
        if height > 0:
            self._default_page_height = height
        # Scalar fallback for <location resolution="..."> value space (square docs only).
        if width > 0:
            self._default_resolution = width

    def _extract_provenance(self, *, doc: DoclingDocument, el: Element) -> list[ProvenanceItem]:
        head_nodes, _ = self._split_element_children_head_body(el)
        return self._provenance_from_location_nodes(doc=doc, nodes=head_nodes)

    def _extract_layer(self, *, el: Element) -> ContentLayer | None:
        r"""Extract content layer from element-head ``<layer value=\"...\"/>``."""
        head_nodes, _ = self._split_element_children_head_body(el)
        return self._layer_from_nodes(head_nodes)

    def _extract_hyperlink(self, el: Element) -> AnyUrl | Path | None:
        """Read the nearest element-head href, including one on an enclosing text host.

        An href applies to all content of its element, so runs inherit it; a host
        holding runs therefore does not carry it itself. Only immediate head nodes
        are inspected at each level. Relative targets and fragments use the model's
        Path representation.
        """
        current: Node | None = el
        while isinstance(current, Element):
            for node in current.childNodes:
                if not self._is_ignorable_head_whitespace(node) and not (
                    isinstance(node, Element) and self._is_element_head_tag(node)
                ):
                    break  # end of the element head
                if isinstance(node, Element) and node.tagName == DocLangToken.HREF.value:
                    uri = node.getAttribute(DocLangAttributeKey.URI.value)
                    if not uri:
                        return None
                    try:
                        return AnyUrl(uri)
                    except ValidationError:
                        return Path(uri)
            current = current.parentNode
        return None

    def _extract_label_value(self, *, el: Element) -> str | None:
        r"""Extract ``<label value=\"...\"/>`` from element head."""
        head_nodes, _ = self._split_element_children_head_body(el)
        return self._label_value_from_nodes(head_nodes)
