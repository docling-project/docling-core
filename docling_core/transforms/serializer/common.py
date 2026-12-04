"""Define base classes for serialization."""

import logging
import re
import sys
import warnings
from abc import abstractmethod
from collections.abc import Iterable
from functools import cached_property, lru_cache
from pathlib import Path, PurePath
from typing import Annotated, Any, ClassVar, Final, Optional, Union
from urllib.parse import quote, urlsplit, urlunsplit

from pydantic import (
    AnyUrl,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    computed_field,
)
from typing_extensions import Self, override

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
    Span,
)
from docling_core.types.doc import (
    ContentLayer,
    DescriptionAnnotation,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    FloatingItem,
    Formatting,
    FormItem,
    InlineGroup,
    KeyValueItem,
    ListGroup,
    NodeItem,
    PictureClassificationData,
    PictureDataType,
    PictureItem,
    PictureMoleculeData,
    RefItem,
    RichTableCell,
    Script,
    SectionHeaderItem,
    TableAnnotationType,
    TableItem,
    TextItem,
    TitleItem,
)
from docling_core.types.doc.document import DOCUMENT_TOKENS_EXPORT_LABELS

_DEFAULT_LABELS = DOCUMENT_TOKENS_EXPORT_LABELS
_DEFAULT_LAYERS = set(ContentLayer)


_logger = logging.getLogger(__name__)

_URI_KEEP_CHARS: Final[str] = "/%:@+,;=~$!&'*"
"""Characters that survive percent-encoding in a link destination.

Includes the RFC 3986 reserved characters that carry meaning in a URI, plus
`%` so that an already-encoded destination is not encoded a second time.
Whitespace and parentheses are deliberately absent: they would end a Markdown
inline link.
"""

_WINDOWS_DRIVE_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z]:/")
"""Matches the drive prefix of an absolute Windows path, e.g. `C:/`."""

SAFE_HYPERLINK_SCHEMES: Final[frozenset[str]] = frozenset(
    {"http", "https", "ftp", "ftps", "sftp", "mailto", "tel", "file"}
)
"""URI schemes that are serialized as live hyperlinks; other schemes keep only the link text."""

_URI_SCHEME: Final[str] = r"[A-Za-z][A-Za-z0-9+.\-]*"
"""A scheme: `ALPHA *( ALPHA / DIGIT / "+" / "-" / "." )`."""

_IRI_PCT_ENCODED: Final[str] = r"%[0-9A-Fa-f]{2}"
"""A complete percent escape, the only spelling a `%` may have in a destination."""

_IRI_PCHAR: Final[str] = r"[A-Za-z0-9\-._~!$&'()*+,;=:@]"
"""ASCII characters of a path segment: unreserved, sub-delims, `:` and `@`."""

_IRI_USERINFO: Final[str] = rf"(?:[A-Za-z0-9\-._~!$&'()*+,;=:]|{_IRI_PCT_ENCODED})*"
"""The part of an authority before its `@`."""

_IRI_IP_LITERAL: Final[str] = r"\[[0-9A-Za-z:._~!$&'()*+,;=\-]*\]"
"""A bracketed host, i.e. an IP literal."""

_IRI_REG_NAME: Final[str] = rf"(?:[A-Za-z0-9\-._~!$&'()*+,;=]|{_IRI_PCT_ENCODED})*"
"""An unbracketed host; a `:` here ends it and starts the port."""

_IRI_AUTHORITY: Final[str] = rf"(?:{_IRI_USERINFO}@)?(?:{_IRI_IP_LITERAL}|{_IRI_REG_NAME})(?::[0-9]*)?"
"""`[ userinfo "@" ] host [ ":" port ]`, where a port is digits."""

_IRI_SEGMENT: Final[str] = rf"(?:{_IRI_PCHAR}|{_IRI_PCT_ENCODED})*"
"""One path segment."""

_IRI_FIRST_SEGMENT: Final[str] = rf"(?:[A-Za-z0-9\-._~!$&'()*+,;=@]|{_IRI_PCT_ENCODED})*"
"""The first segment of a reference without a scheme, where a `:` would read as one."""

_IRI_QUERY: Final[str] = rf"(?:[A-Za-z0-9\-._~!$&'()*+,;=:@/?]|{_IRI_PCT_ENCODED})*"
"""A query, which may also hold `:` and `/`, but no `#`."""

_IRI_ASCII_RE: Final[re.Pattern[str]] = re.compile(
    # A reference is an authority and a path, a scheme and a path, or a relative path.
    # `//` always starts an authority, so the last two forms cannot read one as a path.
    r"\A(?:"
    rf"(?:{_URI_SCHEME}:)?//{_IRI_AUTHORITY}(?:/{_IRI_SEGMENT})*"
    rf"|{_URI_SCHEME}:(?!//)(?:{_IRI_SEGMENT}(?:/{_IRI_SEGMENT})*)?"
    rf"|(?!//){_IRI_FIRST_SEGMENT}(?:/{_IRI_SEGMENT})*"
    rf")(?:\?{_IRI_QUERY})?(?:#{_IRI_QUERY})?\Z"
)
"""The ASCII structure of an IRI reference, i.e. of a URI reference (RFC 3986, RFC 3987)."""

_IRI_UCSCHAR_RANGES: Final[tuple[tuple[int, int], ...]] = (
    (0x00A0, 0xD7FF),
    (0xF900, 0xFDCF),
    (0xFDF0, 0xFFEF),
    (0x10000, 0x1FFFD),
    (0x20000, 0x2FFFD),
    (0x30000, 0x3FFFD),
    (0x40000, 0x4FFFD),
    (0x50000, 0x5FFFD),
    (0x60000, 0x6FFFD),
    (0x70000, 0x7FFFD),
    (0x80000, 0x8FFFD),
    (0x90000, 0x9FFFD),
    (0xA0000, 0xAFFFD),
    (0xB0000, 0xBFFFD),
    (0xC0000, 0xCFFFD),
    (0xD0000, 0xDFFFD),
    (0xE1000, 0xEFFFD),
)
"""`ucschar`, the non-ASCII characters an IRI may contain literally (RFC 3987)."""

_IRI_ALLOWED_ASCII: Final[frozenset[str]] = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~!$&'()*+,;=:@/?#[]%"
)
"""ASCII characters that may appear literally in an IRI reference."""

_IRI_BAD_PERCENT_RE: Final[re.Pattern[str]] = re.compile(r"%(?![0-9A-Fa-f]{2})")
"""A `%` that does not start a complete escape, i.e. a literal percent sign."""

_IRI_SEGMENT_END_RE: Final[re.Pattern[str]] = re.compile(r"[/?#]")
"""The first character after the path segment in progress, i.e. where the next component starts."""

_IRI_SCHEME_ONLY_RE: Final[re.Pattern[str]] = re.compile(_URI_SCHEME)
"""A string that reads as a scheme, i.e. whose leading `:` starts an absolute reference."""

_IRI_AUTHORITY_START_RE: Final[re.Pattern[str]] = re.compile(rf"\A(?:{_URI_SCHEME}:)?//")
"""A reference that starts with an authority, i.e. whose host is written after `//`."""

_IRI_DATA_URI_RE: Final[re.Pattern[str]] = re.compile(
    r"data:(?!//)[A-Za-z0-9\-._~!$&'()*+;=:@/]*;base64,[A-Za-z0-9+/=]*"
)
"""A base64 `data:` URI whose media type is a plain path, never an authority; always a valid IRI reference."""

_IRI_CACHE_SIZE: Final[int] = 4096
"""Entries kept by `_encode_iri_reference_cached`; one per distinct destination of a group."""

_IRI_CACHEABLE_LENGTH: Final[int] = 4096
"""Longest destination cached; a large payload is encoded again instead of being pinned in memory."""

_URI_SCHEME_RE: Final[re.Pattern[str]] = re.compile(rf"({_URI_SCHEME}):")
_URI_IGNORED_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"[\t\r\n]")
_URI_LEADING_CHARS: Final[str] = "".join(chr(c) for c in range(0x21))

_MD_DESTINATION_UNSAFE_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x20\x7f()<>\"\\]")
_MD_ENTITY_RE: Final[re.Pattern[str]] = re.compile(r"&(?=#?\w+;)")


def _escape_uri_path(value: AnyUrl | PurePath) -> str:
    """Encode a URL or filesystem path as a link destination.

    Used for Markdown link destinations and HTML `src` values alike. Handles URLs of
    any scheme (https/s3/ftp/...) as well as POSIX and Windows paths, keeps relative
    paths relative, and never double-encodes. A Windows path is recognized by either
    flavour, so a document authored on Windows still resolves when it is exported on
    POSIX.

    The only destination this gives a ``file://`` scheme to is an absolute Windows
    path, where it is the sole spelling a renderer cannot misread as a URL scheme
    (``C:``) or as an authority (``//server``). A URL that already carries the
    scheme is passed through, since dropping it would turn an absolute filesystem
    reference into a root-relative URL.

    Known limitation: a backslash in a `PosixPath` string is ambiguous.
    It may be a Windows separator surviving a JSON round-trip (correct to
    convert) or a literal filename character (where converting it to `/`
    would split one component into two). The two cases are indistinguishable
    from `str()`. In practice this is not a concern because `ImageRef.uri`
    is always populated from native filesystem operations, so a `PosixPath`
    can only carry a literal backslash if the caller explicitly constructed one.

    Args:
        value: The URL or path to encode.

    Returns:
        A percent-encoded link destination.
    """
    keep = _URI_KEEP_CHARS
    # A backslash is both the Windows separator and a Markdown escape character, and
    # is read as a separator whatever flavour the path arrives in: a document authored
    # on Windows keeps its backslashes once it is re-read on POSIX, where the flavour
    # can no longer tell. A URL is unaffected, as pydantic normalizes backslashes away
    # when parsing.
    s = str(value).replace("\\", "/")

    if s.startswith("//"):  # In case of a fileshare (//someserver/somefolder)
        host, _, tail = s.lstrip("/").partition("/")  # get the end of the path
        # file://<host>/<path>, with <host> being a possibly empty string.
        return urlunsplit(("file", host, quote(f"/{tail}", safe=keep), "", ""))
    if _WINDOWS_DRIVE_RE.match(s):  # In case of a Windows filename with drive letter
        # file://<full_path_with_filename>
        return urlunsplit(("file", "", quote(f"/{s}", safe=keep), "", ""))

    # A URL keeps its scheme, authority and delimiters; only its components are
    # encoded. A single-character scheme cannot be real, so it is read as a path.
    parts = urlsplit(s)
    if len(parts.scheme) > 1:
        return urlunsplit(
            (
                parts.scheme,
                parts.netloc,
                quote(parts.path, safe=keep),
                quote(parts.query, safe=keep + "="),
                quote(parts.fragment, safe=keep),
            )
        )

    # A relative or root-relative local path.
    return quote(s, safe=keep)


class _PageBreakNode(NodeItem):
    """Page break node."""

    prev_page: int
    next_page: int


class _PageBreakSerResult(SerializationResult):
    """Page break serialization result."""

    node: _PageBreakNode


def _iterate_items(
    doc: DoclingDocument,
    layers: set[ContentLayer] | None,
    node: NodeItem | None = None,
    traverse_pictures: bool = False,
    add_page_breaks: bool = False,
    visited: set[str] | None = None,
) -> Iterable[tuple[NodeItem, int]]:
    my_visited: set[str] = visited if visited is not None else set()
    prev_page_nr: int | None = None
    page_break_i = 0
    for item, lvl in doc.iterate_items(
        root=node,
        with_groups=True,
        included_content_layers=layers,
        traverse_pictures=traverse_pictures,
    ):
        if add_page_breaks:
            if isinstance(item, ListGroup | InlineGroup) and item.self_ref not in my_visited:
                # if group starts with new page, yield page break before group node
                my_visited.add(item.self_ref)
                for it, _ in _iterate_items(
                    doc=doc,
                    layers=layers,
                    node=item,
                    traverse_pictures=traverse_pictures,
                    add_page_breaks=add_page_breaks,
                    visited=my_visited,
                ):
                    if isinstance(it, DocItem) and it.prov:
                        page_no = it.prov[0].page_no
                        if prev_page_nr is not None and page_no > prev_page_nr:
                            yield (
                                _PageBreakNode(
                                    self_ref=f"#/pb/{page_break_i}",
                                    prev_page=prev_page_nr,
                                    next_page=page_no,
                                ),
                                lvl,
                            )
                        break
            elif isinstance(item, DocItem) and item.prov:
                page_no = item.prov[0].page_no
                if prev_page_nr is None or page_no > prev_page_nr:
                    if prev_page_nr is not None:  # close previous range
                        yield (
                            _PageBreakNode(
                                self_ref=f"#/pb/{page_break_i}",
                                prev_page=prev_page_nr,
                                next_page=page_no,
                            ),
                            lvl,
                        )
                        page_break_i += 1
                    prev_page_nr = page_no
        yield item, lvl


def _get_annotation_text(
    annotation: PictureDataType | TableAnnotationType,
) -> str | None:
    result = None
    if isinstance(annotation, PictureClassificationData):
        predicted_class = annotation.predicted_classes[0].class_name if annotation.predicted_classes else None
        if predicted_class is not None:
            result = predicted_class.replace("_", " ")
    elif isinstance(annotation, DescriptionAnnotation):
        result = annotation.text
    elif isinstance(annotation, PictureMoleculeData):
        result = annotation.smi
    return result


def create_ser_result(
    *,
    text: str = "",
    span_source: DocItem | list[SerializationResult] = [],
) -> SerializationResult:
    """Function for creating `SerializationResult` instances.

    Args:
        text: the text the use. Defaults to "".
        span_source: the item or list of results to use as span source. Defaults to [].

    Returns:
        The created `SerializationResult`.
    """
    spans: list[Span]
    if isinstance(span_source, DocItem):
        spans = [Span(item=span_source)]
    else:
        results: list[SerializationResult] = span_source
        spans = []
        span_ids: set[str] = set()
        for ser_res in results:
            for span in ser_res.spans:
                if (span_id := span.item.self_ref) not in span_ids:
                    span_ids.add(span_id)
                    spans.append(span)
    return SerializationResult(
        text=text,
        spans=spans,
    )


def get_inline_content_group(item: TextItem, doc: DoclingDocument) -> InlineGroup | None:
    """Return the inline group that holds the content of a text item with empty text.

    Rich items keep their content in a leading `InlineGroup` child instead of in
    `item.text`. Titles and section headers may own further children after that
    group (the section body), so the group is still their content. For any other
    item, the group only counts when it is the sole child.

    Args:
        item: The text item to inspect.
        doc: The document used to resolve the item's children.

    Returns:
        The leading inline group holding the item's content, or `None` if the item
        does not represent its content that way.
    """
    if item.text or not item.children:
        return None
    if len(item.children) > 1 and not isinstance(item, TitleItem | SectionHeaderItem):
        return None
    first_child = item.children[0].resolve(doc)
    return first_child if isinstance(first_child, InlineGroup) else None


def hyperlink_uri(hyperlink: AnyUrl | PurePath) -> str:
    """Render a hyperlink destination as a portable URI string.

    A `Path` hyperlink that a parser read out of a document is a native path, so
    on Windows `str()` yields backslash separators and the exported destination
    stops being a portable URI. `Path.as_posix()` normalizes separators to `/`
    and leaves everything else untouched, so `?`/`#` delimiters, percent escapes
    and spaces keep their meaning. URLs are unaffected by definition.

    Args:
        hyperlink: The hyperlink destination. `PurePath` (rather than `Path`) is
            accepted so foreign spellings such as `PureWindowsPath` can be
            normalized directly in tests; `AnyUrl` values are returned unchanged.

    Returns:
        A portable URI string with `/` path separators.
    """
    if isinstance(hyperlink, PurePath):
        return hyperlink.as_posix()
    return str(hyperlink)


def _is_iri_ucschar(char: str) -> bool:
    """Whether a non-ASCII character may appear literally in an IRI (RFC 3987 `ucschar`)."""
    codepoint = ord(char)
    return any(low <= codepoint <= high for low, high in _IRI_UCSCHAR_RANGES)


def is_valid_iri_reference(value: str) -> bool:
    """Tell whether a hyperlink destination is a valid IRI reference.

    Hyperlink destinations come from the converted document, where `Path` accepts any
    string, e.g. the text of an image attribution that a PDF author used as the target
    of a link. DocLang defines the `uri` attribute of `<href>` and `<src>` as an IRI
    reference (RFC 3987), so that is the rule the serializer follows;
    `encode_iri_reference` repairs a destination that does not satisfy it.

    The check is conservative for `iprivate` characters (U+E000 to U+F8FF): RFC 3987
    allows them literally in a query, but they are rejected here and percent-encoded by
    `encode_iri_reference`, which is always a valid spelling.

    Args:
        value: The hyperlink destination, e.g. as returned by `hyperlink_uri`.

    Returns:
        `True` if the value is an IRI reference, absolute or relative.
    """
    if not value.isascii():
        if not all(_is_iri_ucschar(char) for char in value if not char.isascii()):
            return False
        # A `ucschar` is allowed wherever an ASCII unreserved character is. Substitute
        # `_` (unreserved, but neither ALPHA nor DIGIT, hence neither a scheme start nor
        # a hex digit) so that a non-ASCII character cannot be read as either.
        value = "".join("_" if not char.isascii() else char for char in value)
    return _IRI_ASCII_RE.match(value) is not None


def encode_iri_reference(value: str) -> str | None:
    """Return a hyperlink destination as an IRI reference, percent-encoding what it cannot hold.

    A destination that is not a valid IRI reference is repaired where that is possible:
    a `%` that does not start an escape becomes `%25`, a `#` after the first one becomes
    `%23`, a `:` that would read as a scheme is escaped, a bracket outside an IP literal
    is escaped, and any other character an IRI cannot carry is percent-encoded. A value
    that is already a valid IRI reference is returned unchanged, so encoding is
    idempotent. It is not lossless: a literal `%XX` in a destination is indistinguishable
    from an escape, so it is kept and decoded as one on the way back.

    Args:
        value: The hyperlink destination, e.g. as returned by `hyperlink_uri`.

    Returns:
        The destination as an IRI reference, or `None` when it cannot be made one, for
        example because it contains a lone surrogate.
    """
    # A base64 `data:` URI is a valid reference on its own; checking it here keeps a
    # multi-megabyte payload out of the cache and out of the character-by-character path.
    if value.startswith("data:") and _IRI_DATA_URI_RE.fullmatch(value) is not None:
        return value
    if len(value) > _IRI_CACHEABLE_LENGTH:
        return _encode_iri_reference(value)
    # The serializer encodes the same run once per enclosing group (see `_shared_href`),
    # so the cache runs the encoder once per distinct destination and leaves a lookup,
    # rather than the grammar and repair, on the repeated calls.
    return _encode_iri_reference_cached(value)


@lru_cache(maxsize=_IRI_CACHE_SIZE)
def _encode_iri_reference_cached(value: str) -> str | None:
    """Return `encode_iri_reference(value)`, remembering the result for the next run."""
    return _encode_iri_reference(value)


def _encode_iri_reference(value: str) -> str | None:
    """Return a hyperlink destination as an IRI reference, percent-encoding what it cannot hold."""
    if is_valid_iri_reference(value):
        return value
    repaired = _repair_iri_reference(value)
    return repaired if repaired is not None and is_valid_iri_reference(repaired) else None


def _repair_iri_reference(value: str) -> str | None:
    """Percent-encode the parts of a destination that an IRI reference cannot carry literally."""
    # A `%` that does not start a complete escape is a literal percent sign.
    value = _IRI_BAD_PERCENT_RE.sub("%25", value)
    # Only the first `#` delimits the fragment.
    head, separator, fragment = value.partition("#")
    value = head + separator + fragment.replace("#", "%23")
    # A `:` in the first segment of a reference without a scheme would be read as a scheme.
    segment_end = _IRI_SEGMENT_END_RE.search(value)
    end = segment_end.start() if segment_end is not None else len(value)
    first_segment = value[:end]
    colon = first_segment.find(":")
    if colon != -1 and _IRI_SCHEME_ONLY_RE.fullmatch(first_segment[:colon]) is None:
        value = first_segment.replace(":", "%3A") + value[end:]
    # `[` and `]` are only allowed around the host of an authority.
    start = stop = 0
    if (authority := _IRI_AUTHORITY_START_RE.match(value)) is not None:
        start = authority.end()
        tail = _IRI_SEGMENT_END_RE.search(value, start)
        stop = tail.start() if tail is not None else len(value)
    value = (
        value[:start].replace("[", "%5B").replace("]", "%5D")
        + value[start:stop]
        + value[stop:].replace("[", "%5B").replace("]", "%5D")
    )
    encoded: list[str] = []
    for char in value:
        if char.isascii():
            encoded.append(char if char in _IRI_ALLOWED_ASCII else f"%{ord(char):02X}")
            continue
        if _is_iri_ucschar(char):
            encoded.append(char)
            continue
        escaped = _percent_encode(char)
        if escaped is None:
            return None
        encoded.append(escaped)
    return "".join(encoded)


def _percent_encode(char: str) -> str | None:
    """Percent-encode one character as UTF-8, or `None` when it is a lone surrogate."""
    try:
        return quote(char, safe="")
    except UnicodeEncodeError:
        return None


def is_safe_hyperlink(uri: str) -> bool:
    """Tell whether a hyperlink destination may be rendered as a live link.

    Hyperlink destinations come from the converted document, where `Path` accepts
    any string and `AnyUrl` accepts any scheme. A destination with an active
    scheme such as `javascript:` or `data:` must not become a clickable link.

    The scheme is read the way browsers do: leading control characters and spaces
    are ignored and tabs and newlines are removed anywhere. A destination without
    a scheme is a relative reference. A single-letter scheme is a Windows drive
    (`C:/...`), i.e. a path.

    Args:
        uri: The hyperlink destination, e.g. as returned by `hyperlink_uri`.

    Returns:
        `True` if the destination is relative or uses an allowlisted scheme.
    """
    cleaned = _URI_IGNORED_CHARS_RE.sub("", uri).lstrip(_URI_LEADING_CHARS)
    match = _URI_SCHEME_RE.match(cleaned)
    if match is None:
        return True
    scheme = match.group(1).lower()
    return len(scheme) == 1 or scheme in SAFE_HYPERLINK_SCHEMES


def markdown_link_destination(hyperlink: AnyUrl | PurePath) -> str:
    """Render a hyperlink destination that cannot end a Markdown inline link early.

    Percent-encodes control characters, whitespace, parentheses, angle brackets,
    double quotes and backslashes, which would otherwise end the destination and
    let the rest of the address be parsed as Markdown or raw HTML. An `&` that
    starts an HTML entity is escaped as `&amp;`, since Markdown renderers decode
    entities in destinations. Other characters are kept as they are.

    Args:
        hyperlink: The hyperlink destination.

    Returns:
        A string that can be used inside `[text](...)`.
    """
    res = _MD_ENTITY_RE.sub("&amp;", hyperlink_uri(hyperlink))
    return _MD_DESTINATION_UNSAFE_RE.sub(lambda m: f"%{ord(m.group()):02X}", res)


class CommonParams(BaseModel):
    """Common serialization parameters."""

    # allowlists with non-recursive semantics, i.e. if a list group node is outside the
    # range and some of its children items are within, they will be serialized.
    # Table cell subtrees are content of their table and are excluded with it.
    labels: set[DocItemLabel] = _DEFAULT_LABELS
    layers: set[ContentLayer] = _DEFAULT_LAYERS
    pages: set[int] | None = None  # None means all pages are allowed

    # slice-like semantics: start is included, stop is excluded
    start_idx: NonNegativeInt = 0
    stop_idx: NonNegativeInt = sys.maxsize

    include_non_meta: bool = True

    include_formatting: bool = True
    include_hyperlinks: bool = True
    caption_delim: str = " "
    use_legacy_annotations: bool = Field(
        default=False,
        description="Use legacy annotation serialization.",
        deprecated="Ignored field; legacy annotations considered only when meta not present.",
    )
    allowed_meta_names: set[str] | None = Field(
        default=None,
        description="Meta name to allow; None means all meta names are allowed.",
    )
    blocked_meta_names: set[str] = Field(
        default_factory=set,
        description="Meta name to block; takes precedence over allowed_meta_names.",
    )
    traverse_pictures: Annotated[
        bool,
        Field(
            description="Whether to traverse into picture objects to serialize their children (e.g., text objects).",
        ),
    ] = False

    def merge_with_patch(self, patch: dict[str, Any]) -> Self:
        """Create an instance by merging the provided patch dict on top of self."""
        res = self.model_copy(update=patch)
        return res


class DocSerializer(BaseModel, BaseDocSerializer):
    """Class for document serializers."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    doc: DoclingDocument

    text_serializer: BaseTextSerializer
    table_serializer: BaseTableSerializer
    picture_serializer: BasePictureSerializer
    key_value_serializer: BaseKeyValueSerializer
    form_serializer: BaseFormSerializer
    fallback_serializer: BaseFallbackSerializer

    list_serializer: BaseListSerializer
    inline_serializer: BaseInlineSerializer

    meta_serializer: BaseMetaSerializer | None = None
    annotation_serializer: BaseAnnotationSerializer

    params: CommonParams = CommonParams()

    # Move whitespace at the edges of a run outside the formatting/hyperlink markers.
    # Off for formats whose own whitespace channel must keep it inside the markup
    # (DocLang wraps it in `<content>`), on where adjacency breaks the markup (Markdown).
    hoist_decoration_whitespace: ClassVar[bool] = False

    _excluded_refs_cache: dict[str, set[str]] = {}

    @computed_field  # type: ignore[misc]
    @cached_property
    def _captions_of_some_item(self) -> set[str]:
        layers = set(ContentLayer)  # TODO review
        refs = {
            cap.cref
            for (item, _) in self.doc.iterate_items(
                with_groups=True,
                traverse_pictures=True,
                included_content_layers=layers,
            )
            for cap in (item.captions if isinstance(item, FloatingItem) else [])
        }
        return refs

    @computed_field  # type: ignore[misc]
    @cached_property
    def _footnotes_of_some_item(self) -> set[str]:
        layers = set(ContentLayer)  # TODO review
        refs = {
            ftn.cref
            for (item, _) in self.doc.iterate_items(
                with_groups=True,
                traverse_pictures=True,
                included_content_layers=layers,
            )
            for ftn in (item.footnotes if isinstance(item, FloatingItem) else [])
        }
        return refs

    @override
    def get_excluded_refs(self, **kwargs: Any) -> set[str]:
        """References to excluded items."""
        params = self.params.merge_with_patch(patch=kwargs)
        params_json = params.model_dump_json()
        refs = self._excluded_refs_cache.get(params_json)
        if refs is None:
            track_pages = self._track_pages() if params.pages is not None else {}
            refs = {
                item.self_ref
                for ix, (item, _) in enumerate(
                    _iterate_items(
                        doc=self.doc,
                        traverse_pictures=True,
                        layers=params.layers,
                    )
                )
                if (
                    (ix < params.start_idx or ix >= params.stop_idx)
                    or (
                        isinstance(item, DocItem)
                        and (
                            item.label not in params.labels
                            or item.content_layer not in params.layers
                            or (
                                params.pages is not None
                                and (item.prov[0].page_no if item.prov else track_pages.get(item.self_ref))
                                not in params.pages
                            )
                        )
                    )
                )
            }
            # Rich cells own subtrees, unlike plain cells whose content lives in data.
            # Exclude both representations with the table; leave captions independent.
            for table in self.doc.tables:
                if table.self_ref in refs or table.content_layer not in params.layers:
                    refs.add(table.self_ref)
                    for cell in table.data.table_cells:
                        if isinstance(cell, RichTableCell):
                            refs.update(
                                node.self_ref
                                for node, _ in self.doc.iterate_items(
                                    root=cell.ref.resolve(self.doc),
                                    with_groups=True,
                                    traverse_pictures=True,
                                    included_content_layers=set(ContentLayer),
                                )
                            )
            self._excluded_refs_cache[params_json] = refs
        return refs

    def _track_pages(self) -> dict[str, int]:
        """The page of each item inside a located track: cues have no location of their own."""
        pages: dict[str, int] = {}
        for track in self.doc.tracks:
            if not track.prov:
                continue
            for node, _ in self.doc.iterate_items(
                root=track, with_groups=True, traverse_pictures=True, included_content_layers=set(ContentLayer)
            ):
                if node is not track:
                    pages.setdefault(node.self_ref, track.prov[0].page_no)
        return pages

    @abstractmethod
    def serialize_doc(
        self,
        *,
        parts: list[SerializationResult],
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a document out of its parts."""
        ...

    def _serialize_body(self, **kwargs) -> SerializationResult:
        """Serialize the document body."""
        subparts = self.get_parts(**kwargs)
        res = self.serialize_doc(parts=subparts, **kwargs)
        return res

    def _meta_is_wrapped(self) -> bool:
        return False

    def _item_wraps_meta(self, item: NodeItem) -> bool:
        """Whether the item's serializer handles meta wrapping internally."""
        return False

    def _meta_position(self) -> str:
        """Where the meta block should be placed relative to the item content.

        Returns "after" (default) or "before".
        """
        return "after"

    @override
    def serialize(
        self,
        *,
        item: NodeItem | None = None,
        list_level: int = 0,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,  # refs of visited items
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a given node."""
        my_visited: set[str] = visited if visited is not None else set()
        parts: list[SerializationResult] = []
        delim: str = kwargs.get("delim", "\n")
        my_params = self.params.model_copy(update=kwargs)
        my_kwargs = {**self.params.model_dump(), **kwargs}
        empty_res = create_ser_result()

        my_item = item or self.doc.body

        meta_position = self._meta_position()

        if my_item == self.doc.body:
            body_meta_part: SerializationResult | None = None
            if my_item.meta and not self._meta_is_wrapped():
                candidate = self.serialize_meta(item=my_item, **my_kwargs)
                if candidate.text:
                    body_meta_part = candidate
                    if meta_position == "before":
                        parts.append(body_meta_part)

            if my_item.self_ref not in my_visited:
                my_visited.add(my_item.self_ref)
                part = self._serialize_body(**my_kwargs)
                if part.text:
                    parts.append(part)
                if body_meta_part is not None and meta_position == "after":
                    parts.append(body_meta_part)
                return create_ser_result(
                    text=delim.join([p.text for p in parts if p.text]),
                    span_source=parts,
                )
            else:
                return empty_res

        my_visited.add(my_item.self_ref)

        meta_part: SerializationResult | None = None
        if my_item.meta and not self._meta_is_wrapped() and not self._item_wraps_meta(my_item):
            candidate = self.serialize_meta(item=my_item, **my_kwargs)
            if candidate.text:
                meta_part = candidate
                if meta_position == "before":
                    parts.append(meta_part)

        if my_params.include_non_meta:
            ########
            # groups
            ########
            if isinstance(my_item, ListGroup):
                part = self.list_serializer.serialize(
                    item=my_item,
                    doc_serializer=self,
                    doc=self.doc,
                    list_level=list_level,
                    is_inline_scope=is_inline_scope,
                    visited=my_visited,
                    **my_kwargs,
                )
            elif isinstance(my_item, InlineGroup):
                part = self.inline_serializer.serialize(
                    item=my_item,
                    doc_serializer=self,
                    doc=self.doc,
                    list_level=list_level,
                    visited=my_visited,
                    **my_kwargs,
                )
            ###########
            # doc items
            ###########
            elif isinstance(my_item, TextItem):
                if my_item.self_ref in self._captions_of_some_item:
                    # those captions will be handled by the floating item holding them
                    return empty_res
                elif my_item.self_ref in self._footnotes_of_some_item:
                    # those footnotes will be handled by the floating item holding them
                    return empty_res
                else:
                    part = (
                        self.text_serializer.serialize(
                            item=my_item,
                            doc_serializer=self,
                            doc=self.doc,
                            is_inline_scope=is_inline_scope,
                            visited=my_visited,
                            **my_kwargs,
                        )
                        if my_item.self_ref not in self.get_excluded_refs(**kwargs)
                        else empty_res
                    )
            elif isinstance(my_item, TableItem):
                part = self.table_serializer.serialize(
                    item=my_item,
                    doc_serializer=self,
                    doc=self.doc,
                    visited=my_visited,
                    **my_kwargs,
                )
            elif isinstance(my_item, PictureItem):
                part = self.picture_serializer.serialize(
                    item=my_item,
                    doc_serializer=self,
                    doc=self.doc,
                    visited=my_visited,
                    **my_kwargs,
                )
            elif isinstance(my_item, KeyValueItem):
                part = self.key_value_serializer.serialize(
                    item=my_item,
                    doc_serializer=self,
                    doc=self.doc,
                    **my_kwargs,
                )
            elif isinstance(my_item, FormItem):
                part = self.form_serializer.serialize(
                    item=my_item,
                    doc_serializer=self,
                    doc=self.doc,
                    **my_kwargs,
                )
            elif isinstance(my_item, _PageBreakNode):
                # returned as such, so that the combining scope can tell a page
                # break apart from ordinary content
                return _PageBreakSerResult(
                    text=self._create_page_break(node=my_item),
                    node=my_item,
                )
            else:
                part = self.fallback_serializer.serialize(
                    item=my_item,
                    doc_serializer=self,
                    doc=self.doc,
                    visited=my_visited,
                    **my_kwargs,
                )
            parts.append(part)

        if meta_part is not None and meta_position == "after":
            parts.append(meta_part)

        return create_ser_result(text=delim.join([p.text for p in parts if p.text]), span_source=parts)

    def _skip_in_walk(self, *, node: NodeItem, root: NodeItem | None) -> bool:
        """Skip satellite descendants unless the walk starts inside that satellite."""
        nested = self._satellite_descendants
        return node.self_ref in nested and (
            root is None or (root.self_ref not in nested and root.self_ref not in self._satellites_of_some_item)
        )

    @cached_property
    def _satellites_of_some_item(self) -> set[str]:
        """The captions emitted by their floating item."""
        return self._captions_of_some_item

    @cached_property
    def _satellite_descendants(self) -> set[str]:
        """Content emitted inside a satellite must not appear again in the outer walk."""
        return {
            node.self_ref
            for ref in self._satellites_of_some_item
            for node, _ in self.doc.iterate_items(
                root=RefItem(cref=ref).resolve(self.doc),
                with_groups=True,
                traverse_pictures=True,
                included_content_layers=set(ContentLayer),
            )
            if node.self_ref != ref
        }

    @override
    def get_parts(
        self,
        item: NodeItem | None = None,
        *,
        traverse_pictures: bool = False,
        list_level: int = 0,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,  # refs of visited items
        **kwargs: Any,
    ) -> list[SerializationResult]:
        """Get the components to be combined for serializing this node."""
        parts: list[SerializationResult] = []
        my_visited: set[str] = visited if visited is not None else set()
        params = self.params.merge_with_patch(patch=kwargs)
        add_content = True

        if hasattr(params, "add_content"):
            add_content = getattr(params, "add_content")

        for node, lvl in _iterate_items(
            node=item,
            doc=self.doc,
            layers=params.layers,
            traverse_pictures=params.traverse_pictures,
            add_page_breaks=self.requires_page_break(),
        ):
            if node.self_ref in my_visited or self._skip_in_walk(node=node, root=item):
                continue
            else:
                my_visited.add(node.self_ref)

            part = self.serialize(
                item=node,
                list_level=list_level,
                is_inline_scope=is_inline_scope,
                visited=my_visited,
                **(dict(level=lvl) | kwargs),
            )
            if part.text or not add_content:
                parts.append(part)

        return parts

    @override
    def post_process(
        self,
        text: str,
        *,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | PurePath | None = None,
        **kwargs: Any,
    ) -> str:
        """Apply some text post-processing steps."""
        params = self.params.merge_with_patch(patch=kwargs)

        lead = trail = ""
        res = text
        if self.hoist_decoration_whitespace:
            # Inline runs carry their own significant whitespace, which may sit *inside* a
            # formatted run (common in DOCX/HTML). Decorating it verbatim produces
            # `**bold ** tail`, which CommonMark renders as literal asterisks. Hoist the edge
            # whitespace around the *complete* decoration stack -- hoisting inside an
            # individual formatter would let the hyperlink capture it again.
            core = text.strip()
            if not core:
                # Whitespace-only (or empty) run: no markers, no empty hyperlink.
                return text
            lead = text[: len(text) - len(text.lstrip())]
            trail = text[len(text.rstrip()) :]
            res = core

        if params.include_formatting and formatting:
            if formatting.bold:
                res = self.serialize_bold(text=res, **kwargs)
            if formatting.italic:
                res = self.serialize_italic(text=res, **kwargs)
            if formatting.underline:
                res = self.serialize_underline(text=res, **kwargs)
            if formatting.strikethrough:
                res = self.serialize_strikethrough(text=res, **kwargs)
            if formatting.script == Script.SUB:
                res = self.serialize_subscript(text=res, **kwargs)
            elif formatting.script == Script.SUPER:
                res = self.serialize_superscript(text=res, **kwargs)
        if params.include_hyperlinks and hyperlink:
            if is_safe_hyperlink(hyperlink_uri(hyperlink)):
                res = self.serialize_hyperlink(text=res, hyperlink=hyperlink, **kwargs)
            else:
                _logger.warning("Dropping hyperlink with unsafe scheme; keeping the link text only.")
        return f"{lead}{res}{trail}"

    @override
    def serialize_bold(self, text: str, **kwargs: Any) -> str:
        """Hook for bold formatting serialization."""
        return text

    @override
    def serialize_italic(self, text: str, **kwargs: Any) -> str:
        """Hook for italic formatting serialization."""
        return text

    @override
    def serialize_underline(self, text: str, **kwargs: Any) -> str:
        """Hook for underline formatting serialization."""
        return text

    @override
    def serialize_strikethrough(self, text: str, **kwargs: Any) -> str:
        """Hook for strikethrough formatting serialization."""
        return text

    @override
    def serialize_subscript(self, text: str, **kwargs: Any) -> str:
        """Hook for subscript formatting serialization."""
        return text

    @override
    def serialize_superscript(self, text: str, **kwargs: Any) -> str:
        """Hook for superscript formatting serialization."""
        return text

    @override
    def serialize_hyperlink(
        self,
        text: str,
        hyperlink: AnyUrl | PurePath,
        **kwargs: Any,
    ) -> str:
        """Hook for hyperlink serialization."""
        return text

    @override
    def serialize_captions(
        self,
        item: FloatingItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's captions."""
        params = self.params.merge_with_patch(patch=kwargs)
        results: list[SerializationResult] = []
        if DocItemLabel.CAPTION in params.labels:
            for ref in item.captions:
                caption = ref.resolve(self.doc)
                if (
                    not isinstance(caption, TextItem)
                    or caption.content_layer not in params.layers
                    or caption.self_ref in self.get_excluded_refs(**kwargs)
                ):
                    continue
                parts = [create_ser_result(text=self.post_process(text=caption.text, **kwargs), span_source=caption)]
                parts.extend(self.get_parts(item=caption, is_inline_scope=True, **kwargs))
                results.append(create_ser_result(text=" ".join(p.text for p in parts if p.text), span_source=parts))
            text_res = params.caption_delim.join(r.text for r in results)
        else:
            text_res = ""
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
        if DocItemLabel.FOOTNOTE in params.labels:
            results = [
                create_ser_result(text=it.text, span_source=it)
                for ftn in item.footnotes
                if isinstance(it := ftn.resolve(self.doc), TextItem)
                and it.self_ref not in self.get_excluded_refs(**kwargs)
            ]
            # FIXME: using the caption_delimiter for now ...
            text_res = params.caption_delim.join([r.text for r in results])
            text_res = self.post_process(text=text_res, **kwargs)
        else:
            text_res = ""
        return create_ser_result(text=text_res, span_source=results)

    @override
    def serialize_meta(
        self,
        item: NodeItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's meta."""
        if self.meta_serializer:
            if item.self_ref not in self.get_excluded_refs(**kwargs):
                return self.meta_serializer.serialize(
                    item=item,
                    doc=self.doc,
                    **(self.params.model_dump() | kwargs),
                )
            else:
                return create_ser_result(text="", span_source=item if isinstance(item, DocItem) else [])
        else:
            return create_ser_result(text="", span_source=item if isinstance(item, DocItem) else [])

    # TODO deprecate
    @override
    def serialize_annotations(
        self,
        item: DocItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's annotations."""
        return self.annotation_serializer.serialize(
            item=item,
            doc=self.doc,
            **kwargs,
        )

    def _get_applicable_pages(self) -> list[int] | None:
        pages = {
            item.prov[0].page_no: ...
            for ix, (item, _) in enumerate(
                self.doc.iterate_items(
                    with_groups=True,
                    included_content_layers=self.params.layers,
                    traverse_pictures=True,
                )
            )
            if (
                isinstance(item, DocItem)
                and item.prov
                and (self.params.pages is None or item.prov[0].page_no in self.params.pages)
                and ix >= self.params.start_idx
                and ix < self.params.stop_idx
            )
        }
        return list(pages) or None

    def _create_page_break(self, node: _PageBreakNode) -> str:
        return f"#_#_DOCLING_DOC_PAGE_BREAK_{node.prev_page}_{node.next_page}_#_#"

    def _get_page_breaks(self, text: str) -> Iterable[tuple[str, int, int]]:
        pattern = r"#_#_DOCLING_DOC_PAGE_BREAK_(\d+)_(\d+)_#_#"
        matches = re.finditer(pattern, text)
        for match in matches:
            full_match = match.group(0)
            prev_page_nr = int(match.group(1))
            next_page_nr = int(match.group(2))
            yield (full_match, prev_page_nr, next_page_nr)


def _should_use_legacy_annotations(
    *,
    params: CommonParams,
    item: PictureItem | TableItem,
    kind: str | None = None,
) -> bool:
    if item.meta:
        return False
    # Read the deprecated `include_annotations` flag via __dict__ to avoid triggering
    # its Pydantic deprecation warning before we know whether annotations are present.
    incl_attr = params.__dict__.get("include_annotations")
    if incl_attr is not None and not incl_attr:
        return False
    # Read `annotations` via __dict__ for the same reason: accessing the deprecated
    # property fires a warning even when no annotations exist.  We re-emit the warning
    # manually below, but only when the legacy path will actually be used.
    raw_annotations: list[Any] = item.__dict__.get("annotations", [])
    use_legacy = bool([ann for ann in raw_annotations if ((ann.kind == kind) if kind is not None else True)])
    if use_legacy:
        warnings.warn(
            "Field `annotations` is deprecated; use `meta` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    return use_legacy
