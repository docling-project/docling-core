import base64
import logging
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import groupby
from pathlib import PurePath
from typing import Any, ClassVar, Final, Literal
from urllib.parse import quote, unquote, unquote_to_bytes

from pydantic import AnyUrl, BaseModel, field_validator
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
    _PageBreakNode,
    _PageBreakSerResult,
    _should_use_legacy_annotations,
    create_ser_result,
    get_inline_content_group,
    hyperlink_uri,
    is_safe_hyperlink,
)
from docling_core.transforms.serializer.markdown import (
    _code_span,
    _collect_subtree_text,
    _count_header_rows,
    _longest_backtick_run,
    _mark_subtree_visited,
)
from docling_core.types.doc import (
    BaseMeta,
    CodeItem,
    CodeLanguageLabel,
    ContentLayer,
    DescriptionAnnotation,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    FieldHeadingItem,
    FieldItem,
    FieldRegionItem,
    FieldValueItem,
    FloatingItem,
    Formatting,
    FormItem,
    FormulaItem,
    GroupItem,
    ImageRef,
    ImageRefMode,
    InlineGroup,
    KeyValueItem,
    ListGroup,
    ListItem,
    NodeItem,
    PictureItem,
    PictureTabularChartData,
    RichTableCell,
    SectionHeaderItem,
    TableCell,
    TableItem,
    TabularChartMetaField,
    TextItem,
    TitleItem,
    TrackItem,
)

_logger = logging.getLogger(__name__)

_MAX_LIST_DEPTH: Final[int] = 31
_SCOPE_ARGUMENTS: Final[frozenset[str]] = frozenset(
    {"item", "doc", "doc_serializer", "list_level", "is_inline_scope", "visited", "level", "delim"}
)
_PAGE_BREAK: Final[str] = ":: page-break"
_WRAPPER_DIRECTIVE: Final[str] = "block"

_INLINE_SPECIAL: Final[str] = r"[\\`*_\[\]<{]|&(?=#?[A-Za-z0-9]+;)"
_INLINE_SPECIAL_RE: Final[re.Pattern[str]] = re.compile(_INLINE_SPECIAL)
_INLINE_SPECIAL_BEFORE_MORE_RE: Final[re.Pattern[str]] = re.compile(
    _INLINE_SPECIAL + r"|&(?=#?[A-Za-z0-9]*\Z)|!(?=\Z)|:(?=[a-z][a-z0-9-]*\Z)"
)
_BLOCK_START_RE: Final[re.Pattern[str]] = re.compile(
    r"#{1,6}(?:[ \t]|\Z)|>|[-+](?:[ \t]|\Z)|-[- \t]*\Z|=+[ \t]*\Z|~~~|\||::|%PMD:"
)
_ORDERED_START_RE: Final[re.Pattern[str]] = re.compile(r"([0-9]{1,9})([.)])(?=[ \t]|\Z)")
_CLOSING_HASHES_RE: Final[re.Pattern[str]] = re.compile(r"(^|[ \t])(#+)\Z")
_SECTION_MARKER_RE: Final[re.Pattern[str]] = re.compile(r"^(\\*%PMD:)", re.MULTILINE)
_DELIMITER_CELL_RE: Final[re.Pattern[str]] = re.compile(r":?-+:?")
_URI_SCHEME_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]+:")
_UNSAFE_TARGET_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x20\x7f()<>\"\\`|]|\s")
_TARGET_ENTITY_RE: Final[re.Pattern[str]] = re.compile(r"&(?=#?\w+;)")
_IMAGE_TYPE_RE: Final[re.Pattern[str]] = re.compile(r"image/[a-z0-9.+-]+")
_NUMBER_MARKER_RE: Final[re.Pattern[str]] = re.compile(r"\(?([0-9]{1,9})[.)]?")
_BLANK_FILLER_RE: Final[re.Pattern[str]] = re.compile(r"[_.\u2026\s]*")


@dataclass(frozen=True)
class PmdRun:
    text: str
    kind: Literal["text", "code", "markup"] = "text"
    bold: bool = False
    italic: bool = False
    link: str | None = None
    lang: str | None = None

    @property
    def style(self) -> tuple[bool, bool]:
        return self.bold, self.italic

    @property
    def scope(self) -> tuple[str | None, str | None, tuple[bool, bool]]:
        return self.lang, self.link, self.style

    @property
    def is_space(self) -> bool:
        return self.kind == "text" and not self.text.strip()


class PmdAsset(BaseModel):
    id: str
    media_type: str
    data: str


class PmdSerializationResult(SerializationResult):
    assets: list[PmdAsset] = []
    form_entries: dict[str, str] = {}
    runs: list[PmdRun] | None = None
    marker_width: int | None = None


class PmdParams(CommonParams):
    layers: set[ContentLayer] = {ContentLayer.BODY}
    image_mode: ImageRefMode = ImageRefMode.EMBEDDED
    enable_chart_tables: bool = True
    include_page_breaks: bool = False

    @field_validator("image_mode")
    @classmethod
    def _reject_referenced_images(cls, value: ImageRefMode) -> ImageRefMode:
        if value == ImageRefMode.REFERENCED:
            raise ValueError("Portable Markdown allows no external images: use image_mode EMBEDDED or PLACEHOLDER")
        return value


def _merge_results(
    text: str,
    parts: Sequence[SerializationResult] = (),
    *,
    item: NodeItem | None = None,
    runs: list[PmdRun] | None = None,
    marker_width: int | None = None,
    assets: Sequence[PmdAsset] = (),
    form_entries: dict[str, str] | None = None,
) -> PmdSerializationResult:
    sources = [create_ser_result(span_source=item)] if isinstance(item, DocItem) else []
    merged_assets = {asset.id: asset for asset in assets}
    merged_entries = dict(form_entries or {})
    for part in parts:
        if isinstance(part, PmdSerializationResult):
            for asset in part.assets:
                merged_assets.setdefault(asset.id, asset)
            for name, value in part.form_entries.items():
                merged_entries.setdefault(name, value)
    return PmdSerializationResult(
        text=text,
        spans=create_ser_result(span_source=[*sources, *parts]).spans,
        assets=list(merged_assets.values()),
        form_entries=merged_entries,
        runs=runs,
        marker_width=marker_width,
    )


def _clean(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")


def _single_line(text: str) -> str:
    return " ".join(_clean(text).split())


def _plain_text(runs: Iterable[PmdRun]) -> str:
    return _single_line("".join(run.text for run in runs if run.kind != "markup"))


def _escape_inline(text: str, *, has_more: bool = False) -> str:
    pattern = _INLINE_SPECIAL_BEFORE_MORE_RE if has_more else _INLINE_SPECIAL_RE
    return pattern.sub(r"\\\g<0>", text).replace("\n", "\\\n")


def _escape_line_start(line: str) -> str:
    if _BLOCK_START_RE.match(line):
        return f"\\{line}"
    return _ORDERED_START_RE.sub(r"\1\\\2", line, count=1) if _ORDERED_START_RE.match(line) else line


def _is_emphasis_boundary(char: str | None) -> bool:
    return char is None or char in "\t\n\f" or unicodedata.category(char) == "Zs" or _is_punctuation(char)


def _is_punctuation(char: str) -> bool:
    return unicodedata.category(char)[0] in "PS"


def _may_be_punctuation(char: str) -> bool:
    return _is_punctuation(char) or unicodedata.category(char) == "Cn"


def _can_precede_directive(char: str | None) -> bool:
    return char is None or char.isspace() or (char.isascii() and _is_punctuation(char) and char != ":")


def _opening_char(run: PmdRun) -> str:
    if run.lang:
        return ":"
    if run.link:
        return "["
    return "`" if run.kind == "code" else run.text[0]


def _closing_char(run: PmdRun) -> str:
    if run.lang:
        return "}"
    if run.link:
        return ")"
    return "`" if run.kind == "code" else run.text[-1]


def _merge_equal_runs(runs: Iterable[PmdRun]) -> list[PmdRun]:
    merged: list[PmdRun] = []
    for run in runs:
        previous = merged[-1] if merged else None
        if previous and run.kind != "markup" and previous.kind == run.kind and previous.scope == run.scope:
            merged[-1] = replace(previous, text=previous.text + run.text)
        else:
            merged.append(run)
    return merged


def _hoist_edge_space(runs: Iterable[PmdRun]) -> list[PmdRun]:
    pieces: list[PmdRun] = []
    for run in runs:
        core = run.text.strip() if run.kind == "text" else ""
        if not core:
            if run.text:
                pieces.append(run)
            continue
        start = run.text.index(core)
        for text in (run.text[:start], core, run.text[start + len(core) :]):
            if text:
                pieces.append(replace(run, text=text))

    groups = [list(group) for _, group in groupby(pieces, key=lambda piece: piece.is_space)]
    hoisted: list[PmdRun] = []
    for index, group in enumerate(groups):
        if not group[0].is_space:
            hoisted.extend(group)
            continue
        lang = link = None
        bold = italic = False
        if 0 < index < len(groups) - 1:
            neighbours = [groups[index - 1][-1], *group, groups[index + 1][0]]
            if len({run.lang for run in neighbours}) == 1:
                lang = group[0].lang
                if len({run.link for run in neighbours}) == 1:
                    link = group[0].link
                    if len({run.style for run in neighbours}) == 1:
                        bold, italic = group[0].style
        hoisted.extend(replace(run, lang=lang, link=link, bold=bold, italic=italic) for run in group)
    return hoisted


def _drop_unwritable_languages(runs: list[PmdRun]) -> list[PmdRun]:
    result: list[PmdRun] = []
    for lang, group in groupby(runs, key=lambda run: run.lang):
        members = list(group)
        if lang and result and not _can_precede_directive(_closing_char(result[-1])):
            members = [replace(run, lang=None) for run in members]
        result.extend(members)
    return result


def _raw_segment(runs: list[PmdRun], *, has_more: bool, in_cell: bool) -> str:
    raw = ""
    for index, run in enumerate(runs):
        if run.kind == "markup":
            needs_gap = raw and run.text.startswith(":") and not _can_precede_directive(raw[-1])
            raw += f" {run.text}" if needs_gap else run.text
        elif run.kind == "code" and not (in_cell and "\\|" in run.text):
            raw += _code_span(run.text)
        else:
            raw += _escape_inline(run.text, has_more=has_more or index + 1 < len(runs))
    return raw


def _segments_losing_emphasis(
    raws: list[str],
    widths: list[int],
    before: str | None,
    after: str | None,
) -> set[int]:
    dropped: set[int] = set()
    kept = list(widths)
    last = len(raws) - 1
    for index, raw in enumerate(raws):
        previous_char = raws[index - 1][-1] if index else before
        next_char = raws[index + 1][0] if index < last else after
        opens = not _may_be_punctuation(raw[0]) or _is_emphasis_boundary(previous_char)
        closes = not _may_be_punctuation(raw[-1]) or _is_emphasis_boundary(next_char)
        if kept[index] and not (opens and closes):
            dropped.add(index)
            kept[index] = 0
    for index in range(len(raws)):
        if not kept[index]:
            continue
        opening = kept[index] + (kept[index - 1] if index else 0)
        touching = kept[index + 1] if index < last else 0
        closing = kept[index] + touching
        if (opening + closing) % 3 == 0 and opening % 3:
            loser = index + 1 if touching else index
            dropped.add(loser)
            kept[loser] = 0
    return dropped


def _render_emphasis(runs: list[PmdRun], before: str | None, after: str | None, in_cell: bool) -> str:
    while True:
        segments = [list(group) for _, group in groupby(_merge_equal_runs(runs), key=lambda run: run.style)]
        raws = [
            _raw_segment(
                segment,
                has_more=index + 1 < len(segments) or after not in (None, "]"),
                in_cell=in_cell,
            )
            for index, segment in enumerate(segments)
        ]
        widths = [2 * segment[0].bold + segment[0].italic for segment in segments]
        dropped = _segments_losing_emphasis(raws, widths, before, after)
        if not dropped:
            break
        runs = [
            replace(run, bold=False, italic=False) if index in dropped else run
            for index, segment in enumerate(segments)
            for run in segment
        ]
    rendered = ""
    for segment, raw, width in zip(segments, raws, widths):
        starts_directive = not width and segment[0].kind == "markup" and raw.startswith(":")
        previous_char = rendered[-1] if rendered else before
        if starts_directive and not _can_precede_directive(previous_char):
            rendered += " "
        rendered += f"{'*' * width}{raw}{'*' * width}"
    return rendered


def _render_links(runs: list[PmdRun], before: str | None, after: str | None, in_cell: bool) -> str:
    groups = [list(group) for _, group in groupby(runs, key=lambda run: run.link)]
    rendered = ""
    for index, group in enumerate(groups):
        if link := group[0].link:
            rendered += f"[{_render_emphasis(group, '[', ']', in_cell)}]({link})"
        else:
            previous_char = ")" if index else before
            next_char = "[" if index + 1 < len(groups) else after
            rendered += _render_emphasis(group, previous_char, next_char, in_cell)
    return rendered


def _render_inline(runs: Iterable[PmdRun], *, in_cell: bool = False) -> str:
    pieces = _drop_unwritable_languages(_hoist_edge_space(_merge_equal_runs(runs)))
    groups = [list(group) for _, group in groupby(pieces, key=lambda run: run.lang)]
    rendered = ""
    for index, group in enumerate(groups):
        if lang := group[0].lang:
            rendered += f":span[{_render_links(group, '[', ']', in_cell)}]{{lang={lang}}}"
        else:
            previous_char = _closing_char(groups[index - 1][-1]) if index else None
            next_char = _opening_char(groups[index + 1][0]) if index + 1 < len(groups) else None
            rendered += _render_links(group, previous_char, next_char, in_cell)
    return rendered


def _strip_line(line: list[PmdRun]) -> list[PmdRun]:
    start, end = 0, len(line)
    while start < end and line[start].is_space:
        start += 1
    while end > start and line[end - 1].is_space:
        end -= 1
    stripped = line[start:end]
    if stripped and stripped[0].kind == "text":
        stripped[0] = replace(stripped[0], text=stripped[0].text.lstrip())
    if stripped and stripped[-1].kind == "text":
        stripped[-1] = replace(stripped[-1], text=stripped[-1].text.rstrip())
    return stripped


def _split_lines(runs: Iterable[PmdRun]) -> list[list[PmdRun]]:
    lines: list[list[PmdRun]] = [[]]
    for run in runs:
        if run.kind != "text":
            lines[-1].append(run)
            continue
        first, *rest = run.text.split("\n")
        lines[-1].append(replace(run, text=first))
        lines.extend([replace(run, text=text)] for text in rest)
    return [_strip_line(line) for line in lines]


def _render_paragraph(lines: Iterable[list[PmdRun]]) -> str:
    runs: list[PmdRun] = []
    for line in lines:
        if not line:
            continue
        if runs:
            runs.append(replace(runs[-1], kind="text", text="\n"))
        runs.extend(line)
    return "\n".join(_escape_line_start(line) for line in _render_inline(runs).split("\n"))


def _render_paragraphs(runs: Iterable[PmdRun]) -> str:
    grouped = groupby(_split_lines(runs), key=bool)
    return "\n\n".join(_render_paragraph(lines) for has_content, lines in grouped if has_content)


def _render_single_paragraph(runs: Iterable[PmdRun]) -> str:
    return _render_paragraph(_split_lines(runs))


def _render_single_line(runs: Iterable[PmdRun], *, in_cell: bool = False) -> str:
    flat = [replace(run, text=run.text.replace("\n", " ")) if run.kind == "text" else run for run in runs]
    return _render_inline(_strip_line(flat), in_cell=in_cell)


def _render_cell(runs: Iterable[PmdRun], *, in_header: bool) -> str:
    text = _render_single_line(runs, in_cell=True).replace("|", "\\|")
    if text == "^" or (in_header and _DELIMITER_CELL_RE.fullmatch(text)):
        return f"\\{text}"
    return text


def _runs_of(part: SerializationResult) -> list[PmdRun]:
    if isinstance(part, PmdSerializationResult) and part.runs is not None:
        return part.runs
    if isinstance(part, _PageBreakSerResult):
        return []
    text = _single_line(part.text)
    return [PmdRun(text=text, kind="markup")] if text else []


def _join_runs(groups: Iterable[list[PmdRun]], separator: str = " ") -> list[PmdRun]:
    joined: list[PmdRun] = []
    for group in groups:
        if not group:
            continue
        if joined and not (joined[-1].text[-1:].isspace() or group[0].text[:1].isspace()):
            joined.append(PmdRun(text=separator))
        joined.extend(group)
    return joined


def _inline_result(
    runs: list[PmdRun],
    parts: Sequence[SerializationResult] = (),
    *,
    item: NodeItem | None = None,
    assets: Sequence[PmdAsset] = (),
    form_entries: dict[str, str] | None = None,
) -> PmdSerializationResult:
    text = _render_paragraphs(runs) or "".join(run.text for run in runs)
    return _merge_results(text, parts, item=item, runs=runs, assets=assets, form_entries=form_entries)


def _block_result(parts: Sequence[SerializationResult], *, item: NodeItem | None = None) -> PmdSerializationResult:
    return _merge_results("\n\n".join(part.text for part in parts if part.text), parts, item=item)


def _ref_name(item: NodeItem, prefix: str | None = None) -> str:
    _, collection, index = item.self_ref.split("/")
    return f"{prefix or collection.rstrip('s').replace('_', '-')}-{index}"


def _is_meta_allowed(name: str, params: CommonParams) -> bool:
    is_listed = params.allowed_meta_names is None or name in params.allowed_meta_names
    return is_listed and name not in params.blocked_meta_names


def _allowed_meta(item: NodeItem, name: str, params: CommonParams) -> Any:
    if not _is_meta_allowed(name, params) or not isinstance(item.meta, BaseMeta):
        return None
    return getattr(item.meta, name, None)


def _own_language(item: NodeItem, params: CommonParams) -> str | None:
    language = _allowed_meta(item, "language", params)
    return language.code.value if language else None


def _language_change(item: NodeItem, doc: DoclingDocument, params: CommonParams) -> str | None:
    own = _own_language(item, params)
    if own is None:
        return None
    ancestor = item.parent
    while ancestor is not None:
        node = ancestor.resolve(doc)
        inherited = _own_language(node, params)
        if inherited is not None:
            return None if inherited == own else own
        ancestor = node.parent
    return own


def _directive(name: str, content: str, *, header_columns: int = 0, lang: str | None = None) -> str:
    attributes = [f"header-columns={header_columns}"] if header_columns else []
    if lang:
        attributes.append(f"lang={lang}")
    head = f"::: {name} {{{' '.join(attributes)}}}" if attributes else f"::: {name}"
    return f"{head}\n{content}\n:::"


def _code_block(text: str, info: str) -> str:
    fence = "`" * max(3, _longest_backtick_run(text) + 1)
    content = _SECTION_MARKER_RE.sub(r"\\\1", text)
    return f"{fence}{info}\n{content}\n{fence}"


def _add_to_list_item(item_text: str, block: str, width: int) -> str:
    indent = " " * width
    indented = "\n".join(f"{indent}{line}" if line else "" for line in block.split("\n"))
    if len(item_text) < width:
        return f"{item_text}{indented[len(item_text) :]}"
    return f"{item_text}\n\n{indented}"


def _form_entries(name: str, text: str) -> dict[str, str]:
    value = _single_line(text)
    return {} if _BLANK_FILLER_RE.fullmatch(value) else {name: value}


def _link_target(hyperlink: AnyUrl | PurePath) -> str | None:
    uri = hyperlink_uri(hyperlink)
    if not is_safe_hyperlink(uri):
        _logger.warning("Dropping hyperlink with unsafe scheme; keeping the link text only.")
        return None
    if not _URI_SCHEME_RE.match(uri):
        return None
    encoded = _UNSAFE_TARGET_RE.sub(lambda match: quote(match.group(), safe=""), uri)
    return _TARGET_ENTITY_RE.sub(r"\\&", encoded)


def _decorate_runs(
    runs: Iterable[PmdRun],
    *,
    formatting: Formatting | None,
    hyperlink: AnyUrl | PurePath | None,
    params: CommonParams,
    lang: str | None = None,
) -> list[PmdRun]:
    shown = formatting if params.include_formatting else None
    link = _link_target(hyperlink) if hyperlink and params.include_hyperlinks else None
    return [
        replace(
            run,
            bold=run.bold or bool(shown and shown.bold),
            italic=run.italic or bool(shown and shown.italic),
            link=run.link or link,
            lang=run.lang or lang,
        )
        for run in runs
    ]


def _decode_data_uri(uri: str, fallback_type: str) -> tuple[str, str] | None:
    header, _, payload = uri[len("data:") :].partition(",")
    media_type, *options = (option.strip().lower() for option in header.split(";"))
    media_type = media_type or fallback_type
    if not _IMAGE_TYPE_RE.fullmatch(media_type):
        return None
    if "base64" in options:
        content = base64.b64decode("".join(unquote(payload).split()), validate=True)
    else:
        content = unquote_to_bytes(payload)
    return (media_type, base64.b64encode(content).decode("ascii")) if content else None


def _read_image(item: FloatingItem, doc: DoclingDocument) -> tuple[str, str] | None:
    if item.image and isinstance(item.image.uri, AnyUrl) and item.image.uri.scheme == "data":
        return _decode_data_uri(str(item.image.uri), item.image.mimetype)
    image = item.get_image(doc=doc)
    return ("image/png", ImageRef._to_img_str_pil(image)) if image is not None else None


def _image_asset(item: FloatingItem, doc: DoclingDocument, params: PmdParams) -> PmdAsset | None:
    if params.image_mode != ImageRefMode.EMBEDDED:
        return None
    try:
        image = _read_image(item, doc)
    except Exception as error:
        _logger.warning("Image of %s cannot be read and is left out: %s", item.self_ref, type(error).__name__)
        return None
    if image is None:
        _logger.warning("Image of %s has no embedded data and is left out.", item.self_ref)
        return None
    return PmdAsset(id=_ref_name(item), media_type=image[0], data=image[1])


def _description_result(
    item: FloatingItem,
    doc_serializer: BaseDocSerializer,
    params: CommonParams,
    lang: str | None,
    **kwargs: Any,
) -> PmdSerializationResult:
    runs: list[PmdRun] = []
    if description := _allowed_meta(item, "description", params):
        runs = [PmdRun(text=_clean(description.text))] if description.text.strip() else []
    elif (
        isinstance(item, PictureItem | TableItem)
        and _is_meta_allowed("description", params)
        and _should_use_legacy_annotations(params=params, item=item, kind="description")
    ):
        runs = _runs_of(doc_serializer.serialize_annotations(item=item, **kwargs))
    return _inline_result([replace(run, lang=lang) for run in runs], item=item)


def _tabular_chart(item: PictureItem, params: CommonParams) -> TabularChartMetaField | PictureTabularChartData | None:
    if chart := _allowed_meta(item, "tabular_chart", params):
        return chart
    if _is_meta_allowed("tabular_chart", params) and _should_use_legacy_annotations(
        params=params, item=item, kind="tabular_chart_data"
    ):
        annotations = item.__dict__.get("annotations", [])
        return next(ann for ann in annotations if isinstance(ann, PictureTabularChartData))
    return None


def _image_run(asset: PmdAsset, alternative_text: str) -> PmdRun:
    return PmdRun(text=f"![{_escape_inline(alternative_text)}](asset:{asset.id})", kind="markup")


class PmdTextSerializer(BaseModel, BaseTextSerializer):
    @override
    def serialize(
        self,
        *,
        item: TextItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        is_inline_scope: bool = False,
        list_level: int = 0,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        my_visited = visited if visited is not None else set()
        params = PmdParams(**kwargs)
        lang = _language_change(item, doc, params)
        parts: list[SerializationResult] = []

        if isinstance(item, CodeItem | FormulaItem) and not is_inline_scope and item.text:
            if not item.hyperlink or "\n" in item.text or not _link_target(item.hyperlink):
                block = _code_block(_clean(item.text), self._info_string(item))
                if lang and list_level <= _MAX_LIST_DEPTH:
                    block = _directive(_WRAPPER_DIRECTIVE, block, lang=lang)
                parts.append(_merge_results(block, item=item))
                return self._with_notes(item, parts, doc_serializer, params, lang, False, **kwargs)

        group = self._content_group(item, doc)
        if group is not None and group.self_ref not in my_visited:
            group_result = doc_serializer.serialize(
                item=group, list_level=list_level, is_inline_scope=True, visited=my_visited, **kwargs
            )
            parts.append(group_result)
            runs = _runs_of(group_result)
        else:
            runs = self._own_runs(item)

        entries: dict[str, str] = {}
        is_heading = isinstance(item, TitleItem | SectionHeaderItem | FieldHeadingItem) and not is_inline_scope
        if self._is_field(item, runs):
            name = _ref_name(item, "field")
            entries = _form_entries(name, _plain_text(runs))
            runs = [PmdRun(text=f":field{{name={name}}}", kind="markup")]
        else:
            runs = _decorate_runs(
                runs,
                formatting=item.formatting,
                hyperlink=item.hyperlink,
                params=params,
                lang=None if is_heading else lang,
            )
        if item.label in (DocItemLabel.CHECKBOX_SELECTED, DocItemLabel.CHECKBOX_UNSELECTED):
            name = _ref_name(item, "check")
            entries[name] = "yes" if item.label == DocItemLabel.CHECKBOX_SELECTED else "no"
            runs = _join_runs([[PmdRun(text=f":check{{name={name}}}", kind="markup")], runs])

        if is_heading:
            return _merge_results(self._heading(item, runs, lang), parts, item=item, form_entries=entries)
        if isinstance(item, ListItem) and not is_inline_scope:
            parts.append(_merge_results("", item=item, form_entries=entries))
            return self._list_item(item, runs, parts, doc_serializer, doc, list_level, my_visited, **kwargs)
        result = _inline_result(runs, parts, item=item, form_entries=entries)
        return self._with_notes(item, [result], doc_serializer, params, lang, is_inline_scope, **kwargs)

    @staticmethod
    def _content_group(item: TextItem, doc: DoclingDocument) -> InlineGroup | None:
        if isinstance(item, ListItem) and not item.text and item.children:
            first_child = item.children[0].resolve(doc)
            return first_child if isinstance(first_child, InlineGroup) else None
        return get_inline_content_group(item, doc)

    @staticmethod
    def _own_runs(item: TextItem) -> list[PmdRun]:
        text = _clean(item.text)
        if isinstance(item, FormulaItem) and not text:
            text = _clean(item.orig)
        elif isinstance(item, CodeItem | FormulaItem):
            return [PmdRun(text=text.replace("\n", " "), kind="code")] if text.strip() else []
        return [PmdRun(text=text)] if text else []

    @staticmethod
    def _is_field(item: TextItem, runs: list[PmdRun]) -> bool:
        if item.label == DocItemLabel.EMPTY_VALUE:
            return True
        if not isinstance(item, FieldValueItem) or item.kind != "fillable":
            return False
        return all(run.kind != "markup" for run in runs) and bool(runs or not item.children)

    @staticmethod
    def _info_string(item: CodeItem | FormulaItem) -> str:
        if isinstance(item, FormulaItem):
            return "latex"
        return "" if item.code_language == CodeLanguageLabel.UNKNOWN else item.code_language.value.lower()

    @staticmethod
    def _heading(item: TextItem, runs: list[PmdRun], lang: str | None) -> str:
        text = _CLOSING_HASHES_RE.sub(r"\1\\\2", _render_single_line(runs))
        if not text:
            return ""
        level = min(item.level + 1, 6) if isinstance(item, SectionHeaderItem | FieldHeadingItem) else 1
        attributes = [".title"] if isinstance(item, TitleItem) else []
        if lang:
            attributes.append(f"lang={lang}")
        suffix = f" {{{' '.join(attributes)}}}" if attributes else ""
        return f"{'#' * level} {text}{suffix}"

    @staticmethod
    def _with_notes(
        item: TextItem,
        parts: list[SerializationResult],
        doc_serializer: BaseDocSerializer,
        params: PmdParams,
        lang: str | None,
        is_inline_scope: bool,
        **kwargs: Any,
    ) -> SerializationResult:
        if isinstance(item, FloatingItem):
            notes = [
                doc_serializer.serialize_captions(item=item, **kwargs),
                _description_result(item, doc_serializer, params, lang, **kwargs),
                doc_serializer.serialize_footnotes(item=item, **kwargs),
            ]
            parts = [*parts, *(note for note in notes if note.text)]
        if is_inline_scope:
            return _inline_result(_join_runs(_runs_of(part) for part in parts), parts)
        return parts[0] if len(parts) == 1 else _block_result(parts)

    @staticmethod
    def _marker(item: ListItem, doc: DoclingDocument) -> tuple[str, str]:
        label = _single_line(item.marker)
        if number := _NUMBER_MARKER_RE.fullmatch(label):
            if item.enumerated or label != number.group(1):
                return f"{int(number.group(1))}.", ""
        if any(char.isalnum() for char in label):
            return "-", label
        if not item.enumerated:
            return "-", ""
        position = 1
        group = item.parent.resolve(doc) if item.parent else None
        for child in group.children if isinstance(group, ListGroup) else []:
            if child.cref == item.self_ref:
                break
            sibling = child.resolve(doc)
            position += isinstance(sibling, ListItem) and sibling.enumerated
        return f"{position}.", ""

    def _list_item(
        self,
        item: ListItem,
        runs: list[PmdRun],
        parts: list[SerializationResult],
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        list_level: int,
        visited: set[str],
        **kwargs: Any,
    ) -> SerializationResult:
        marker, label = self._marker(item, doc)
        if label:
            runs = _join_runs([[PmdRun(text=label)], runs])
        children = doc_serializer.get_parts(item=item, list_level=list_level, visited=visited, **kwargs)
        blocks = [text for text in [_render_paragraphs(runs), *(child.text for child in children)] if text]
        all_parts = [*parts, *children]
        if list_level > _MAX_LIST_DEPTH:
            return _merge_results("\n\n".join(blocks), all_parts)
        width = len(marker) + 1
        text = marker
        for block in blocks:
            text = _add_to_list_item(text, block, width)
        return _merge_results(text, all_parts, marker_width=width)


class PmdTableSerializer(BaseTableSerializer):
    @override
    def serialize(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        my_visited = visited if visited is not None else set()
        params = PmdParams(**kwargs)
        excluded_refs = doc_serializer.get_excluded_refs(**kwargs)
        caption = doc_serializer.serialize_captions(item=item, **kwargs)
        footnotes = doc_serializer.serialize_footnotes(item=item, **kwargs)
        lang = _language_change(item, doc, params)
        description = _inline_result([])
        if item.self_ref not in excluded_refs:
            description = _description_result(item, doc_serializer, params, lang, **kwargs)
        if item.self_ref in excluded_refs:
            table = caption
        elif is_inline_scope:
            _mark_subtree_visited(item, doc, my_visited)
            text = _clean(_collect_subtree_text(item, doc, excluded_refs))
            cells = _inline_result([PmdRun(text=text, lang=lang)] if text else [], item=item)
            runs = _join_runs([_runs_of(caption), _runs_of(cells)])
            table = _inline_result(runs, [caption, cells])
        else:
            table = self.serialize_table(
                item=item,
                name=_ref_name(item),
                caption=caption,
                lang=lang,
                doc_serializer=doc_serializer,
                doc=doc,
                visited=my_visited,
                **kwargs,
            )
        if is_inline_scope:
            parts = [table, description, footnotes]
            return _inline_result(_join_runs(_runs_of(part) for part in parts if part.text), parts)
        return _block_result([table, description, footnotes])

    def serialize_table(
        self,
        *,
        item: TableItem,
        name: str,
        caption: SerializationResult,
        lang: str | None,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        visited: set[str],
        **kwargs: Any,
    ) -> SerializationResult:
        grid = item.data.grid
        num_cols = len(grid[0]) if grid else 0
        if not num_cols:
            return caption
        num_headers = _count_header_rows(item)
        cells = [[""] * num_cols for _ in grid]
        claimed = [[False] * num_cols for _ in grid]
        written: set[int] = set()
        parts: list[SerializationResult] = [_merge_results("", item=item), caption]
        has_joins = False

        for row in range(len(grid)):
            for col in range(num_cols):
                if claimed[row][col]:
                    continue
                cell = grid[row][col]
                end_row, end_col = self._joined_area(grid, claimed, row, col, num_headers)
                for r in range(row, end_row):
                    for c in range(col, end_col):
                        claimed[r][c] = True
                        cells[r][c] = "<" if c > col else "^" if r > row else ""
                has_joins = has_joins or end_row - row > 1 or end_col - col > 1
                if id(cell) in written:
                    continue
                written.add(id(cell))
                content = self._cell_content(
                    cell,
                    name=f"{name}-r{row}-c{col}",
                    doc_serializer=doc_serializer,
                    doc=doc,
                    visited=visited,
                    **kwargs,
                )
                parts.append(content)
                cells[row][col] = _render_cell(_runs_of(content), in_header=row < num_headers)

        lines = [f"| {' | '.join(row_cells)} |" for row_cells in cells]
        if not num_headers:
            lines.insert(0, f"| {' | '.join([''] * num_cols)} |")
        lines.insert(max(num_headers, 1), f"| {' | '.join(['---'] * num_cols)} |")
        text = "\n".join(lines)
        header_columns = self._count_header_columns(grid[num_headers:], num_cols)
        if has_joins or header_columns or num_headers > 1 or caption.text or lang:
            content_text = f"{caption.text}\n\n{text}" if caption.text else text
            text = _directive("table", content_text, header_columns=header_columns, lang=lang)
        return _merge_results(text, parts)

    @staticmethod
    def _joined_area(
        grid: list[list[TableCell]], claimed: list[list[bool]], row: int, col: int, num_headers: int
    ) -> tuple[int, int]:
        cell = grid[row][col]
        last_row = num_headers if row < num_headers else len(grid)
        end_col = col + 1
        while end_col < len(grid[row]) and grid[row][end_col] is cell and not claimed[row][end_col]:
            end_col += 1
        end_row = row + 1
        while end_row < last_row and all(
            grid[end_row][c] is cell and not claimed[end_row][c] for c in range(col, end_col)
        ):
            end_row += 1
        return end_row, end_col

    @staticmethod
    def _count_header_columns(body: list[list[TableCell]], num_cols: int) -> int:
        count = 0
        while body and count < num_cols and all(row[count].row_header for row in body):
            count += 1
        return count

    @staticmethod
    def _cell_content(
        cell: TableCell,
        *,
        name: str,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        visited: set[str],
        **kwargs: Any,
    ) -> SerializationResult:
        text = _clean(cell.text)
        content = _inline_result([PmdRun(text=text)] if text else [])
        if isinstance(cell, RichTableCell) and cell.ref.cref not in visited:
            node = cell.ref.resolve(doc)
            parts = doc_serializer.get_parts(item=node, is_inline_scope=True, visited=visited, **kwargs)
            content = _inline_result(_join_runs(_runs_of(part) for part in parts), parts)
            _mark_subtree_visited(node, doc, visited)
        runs = _runs_of(content)
        if not cell.fillable or any(run.kind == "markup" for run in runs):
            return content
        field = PmdRun(text=f":field{{name={name}}}", kind="markup")
        return _inline_result([field], [content], form_entries=_form_entries(name, _plain_text(runs)))


class PmdPictureSerializer(BasePictureSerializer):
    @override
    def serialize(
        self,
        *,
        item: PictureItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        params = PmdParams(**kwargs)
        caption = doc_serializer.serialize_captions(item=item, **kwargs)
        footnotes = doc_serializer.serialize_footnotes(item=item, **kwargs)
        if item.self_ref in doc_serializer.get_excluded_refs(**kwargs):
            parts = [caption, footnotes]
            if is_inline_scope:
                return _inline_result(_join_runs(_runs_of(part) for part in parts), parts)
            return _block_result(parts)

        lang = _language_change(item, doc, params)
        description = _description_result(item, doc_serializer, params, lang, **kwargs)
        asset = _image_asset(item, doc, params)
        if asset:
            alternative = _plain_text(_runs_of(description)) or _plain_text(_runs_of(caption))
            image = _inline_result([_image_run(asset, alternative)], item=item, assets=[asset])
        else:
            image = description

        parts: list[SerializationResult]
        if is_inline_scope:
            chart_text = self._chart_text(item, caption, doc, params)
            parts = [image, caption] if asset else [caption, image]
            parts.extend([chart_text, footnotes])
            return _inline_result(_join_runs(_runs_of(part) for part in parts), parts)

        parts = [caption, image]
        if asset and (caption.text or lang):
            figure_parts = [image, caption]
            content = "\n\n".join(part.text for part in figure_parts if part.text)
            parts = [_merge_results(_directive("figure", content, lang=lang), figure_parts)]
        if chart := self._chart_table(
            item=item, caption=caption, doc_serializer=doc_serializer, doc=doc, visited=visited, **kwargs
        ):
            parts.append(chart)
        parts.append(footnotes)
        shown = [part for part in parts if part.text]
        return image if shown == [image] else _block_result(parts)

    @staticmethod
    def _chart_title(chart: TabularChartMetaField | PictureTabularChartData, caption: SerializationResult) -> str:
        title = _single_line(chart.title or "")
        return "" if title == _plain_text(_runs_of(caption)) else title

    @staticmethod
    def _chart_text(
        item: PictureItem, caption: SerializationResult, doc: DoclingDocument, params: PmdParams
    ) -> SerializationResult:
        chart = _tabular_chart(item, params) if params.enable_chart_tables else None
        if not chart:
            return _inline_result([])
        table = TableItem(self_ref=item.self_ref, data=chart.chart_data)
        texts = [PmdPictureSerializer._chart_title(chart, caption), _clean(_collect_subtree_text(table, doc, set()))]
        return _inline_result(_join_runs([PmdRun(text=text)] for text in texts if text), item=item)

    @staticmethod
    def _chart_table(
        *,
        item: PictureItem,
        caption: SerializationResult,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        visited: set[str] | None,
        **kwargs: Any,
    ) -> SerializationResult | None:
        params = PmdParams(**kwargs)
        chart = _tabular_chart(item, params) if params.enable_chart_tables else None
        if not chart:
            return None
        title = PmdPictureSerializer._chart_title(chart, caption)
        result = PmdTableSerializer().serialize_table(
            item=TableItem(self_ref=item.self_ref, data=chart.chart_data),
            name=_ref_name(item),
            caption=_inline_result([PmdRun(text=title)] if title else []),
            lang=None,
            doc_serializer=doc_serializer,
            doc=doc,
            visited=visited if visited is not None else set(),
            **kwargs,
        )
        return result.model_copy(update={"spans": create_ser_result(span_source=item).spans})


def _skip_legacy_graph(
    item: KeyValueItem | FormItem,
    doc_serializer: BaseDocSerializer,
    doc: DoclingDocument,
    is_inline_scope: bool,
    **kwargs: Any,
) -> SerializationResult:
    description = _inline_result([])
    if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
        _logger.warning("The key-value graph of %s has no Portable Markdown form and is left out.", item.self_ref)
        params = PmdParams(**kwargs)
        lang = _language_change(item, doc, params)
        description = _description_result(item, doc_serializer, params, lang, **kwargs)
    notes = [
        doc_serializer.serialize_captions(item=item, **kwargs),
        description,
        doc_serializer.serialize_footnotes(item=item, **kwargs),
    ]
    if is_inline_scope:
        return _inline_result(_join_runs(_runs_of(note) for note in notes), notes)
    return _block_result(notes)


class PmdKeyValueSerializer(BaseKeyValueSerializer):
    @override
    def serialize(
        self,
        *,
        item: KeyValueItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        is_inline_scope: bool = False,
        **kwargs: Any,
    ) -> SerializationResult:
        return _skip_legacy_graph(item, doc_serializer, doc, is_inline_scope, **kwargs)


class PmdFormSerializer(BaseFormSerializer):
    @override
    def serialize(
        self,
        *,
        item: FormItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        is_inline_scope: bool = False,
        **kwargs: Any,
    ) -> SerializationResult:
        return _skip_legacy_graph(item, doc_serializer, doc, is_inline_scope, **kwargs)


class PmdListSerializer(BaseModel, BaseListSerializer):
    @override
    def serialize(
        self,
        *,
        item: ListGroup,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        list_level: int = 0,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        my_visited = visited if visited is not None else set()
        lang = _language_change(item, doc, PmdParams(**kwargs))
        wraps = bool(lang) and not is_inline_scope and list_level < _MAX_LIST_DEPTH
        content_level = list_level + 1 + wraps
        parts = doc_serializer.get_parts(
            item=item,
            list_level=content_level,
            is_inline_scope=is_inline_scope,
            visited=my_visited,
            **kwargs,
        )
        if is_inline_scope:
            return _inline_result(_join_runs(_runs_of(part) for part in parts), parts)
        if content_level > _MAX_LIST_DEPTH:
            text = "\n\n".join(part.text for part in parts if part.text)
        else:
            text = self._join_items(parts)
        if wraps and text:
            text = _directive(_WRAPPER_DIRECTIVE, text, lang=lang)
        return _merge_results(text, parts)

    @staticmethod
    def _join_items(parts: list[SerializationResult]) -> str:
        items: list[str] = []
        width = 0
        for part in parts:
            if isinstance(part, _PageBreakSerResult):
                items.append(part.text)
                width = 0
            elif isinstance(part, PmdSerializationResult) and part.marker_width is not None:
                items.append(part.text)
                width = part.marker_width
            elif width:
                items[-1] = _add_to_list_item(items[-1], part.text, width)
            else:
                width = 2
                items.append(_add_to_list_item("-", part.text, width))
        text = ""
        for index, current in enumerate(items):
            if index:
                neighbours = (items[index - 1], current)
                is_tight = all(" " in entry and "\n\n" not in entry and entry != _PAGE_BREAK for entry in neighbours)
                text += "\n" if is_tight else "\n\n"
            text += current
        return text


class PmdInlineSerializer(BaseInlineSerializer):
    @override
    def serialize(
        self,
        *,
        item: InlineGroup,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        list_level: int = 0,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        parts = doc_serializer.get_parts(
            item=item,
            list_level=list_level,
            is_inline_scope=True,
            visited=visited if visited is not None else set(),
            **kwargs,
        )
        params = PmdParams(**kwargs)
        runs = _decorate_runs(
            (run for part in parts for run in _runs_of(part)),
            formatting=None,
            hyperlink=None,
            params=params,
            lang=_language_change(item, doc, params),
        )
        return _inline_result(runs, parts)


class PmdFallbackSerializer(BaseFallbackSerializer):
    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        list_level: int = 0,
        is_inline_scope: bool = False,
        visited: set[str] | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        if not isinstance(item, GroupItem | TrackItem | FieldRegionItem | FieldItem):
            _logger.warning("%s has no Portable Markdown form and is left out.", item.self_ref)
            return _merge_results("")
        params = PmdParams(**kwargs)
        lang = _language_change(item, doc, params)
        wraps = bool(lang) and not is_inline_scope and list_level < _MAX_LIST_DEPTH
        parts = doc_serializer.get_parts(
            item=item,
            list_level=list_level + wraps,
            is_inline_scope=is_inline_scope,
            visited=visited if visited is not None else set(),
            **kwargs,
        )
        if isinstance(item, TrackItem):
            parts = [*self._track_head(item, doc_serializer, doc, params, None if wraps else lang, **kwargs), *parts]
        if is_inline_scope:
            return _inline_result(_join_runs(_runs_of(part) for part in parts), parts)
        if isinstance(item, FieldItem):
            parts = self._join_field_texts(parts)
        result = _block_result(parts)
        if wraps and result.text:
            return _merge_results(_directive(_WRAPPER_DIRECTIVE, result.text, lang=lang), parts)
        return result

    @staticmethod
    def _track_head(
        item: TrackItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        params: PmdParams,
        lang: str | None,
        **kwargs: Any,
    ) -> list[SerializationResult]:
        caption = doc_serializer.serialize_captions(item=item, **kwargs)
        head: list[SerializationResult] = [caption]
        if item.self_ref not in doc_serializer.get_excluded_refs(**kwargs):
            description = _description_result(item, doc_serializer, params, lang, **kwargs)
            if item.image is not None and (asset := _image_asset(item, doc, params)):
                alternative = _plain_text(_runs_of(description)) or _plain_text(_runs_of(caption))
                head.append(_inline_result([_image_run(asset, alternative)], item=item, assets=[asset]))
            else:
                head.append(description)
        head.append(doc_serializer.serialize_footnotes(item=item, **kwargs))
        return [part for part in head if part.text]

    @staticmethod
    def _join_field_texts(parts: list[SerializationResult]) -> list[SerializationResult]:
        joined: list[SerializationResult] = []
        texts: list[SerializationResult] = []
        for part in [*parts, None]:
            if isinstance(part, PmdSerializationResult) and part.runs is not None:
                texts.append(part)
                continue
            if texts:
                joined.append(_inline_result(_join_runs(_runs_of(text) for text in texts), texts))
                texts = []
            if part is not None:
                joined.append(part)
        return joined


class PmdMetaSerializer(BaseModel, BaseMetaSerializer):
    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        params = PmdParams(**kwargs)
        summary = _allowed_meta(item, "summary", params)
        keywords = _allowed_meta(item, "keywords", params)
        entries = [
            ("lang", _own_language(item, params) or ""),
            ("subject", summary.text if summary else ""),
            *(("keyword", keyword) for keyword in (keywords.values if keywords else [])),
        ]
        lines = [f"{key}: {value}" for key, text in entries if (value := _single_line(text))]
        return _merge_results("\n".join(lines), item=item)


class PmdAnnotationSerializer(BaseModel, BaseAnnotationSerializer):
    @override
    def serialize(
        self,
        *,
        item: DocItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        texts = [_clean(ann.text) for ann in item.get_annotations() if isinstance(ann, DescriptionAnnotation)]
        return _inline_result([PmdRun(text="\n\n".join(texts))] if texts else [], item=item)


class PmdDocSerializer(DocSerializer):
    text_serializer: BaseTextSerializer = PmdTextSerializer()
    table_serializer: BaseTableSerializer = PmdTableSerializer()
    picture_serializer: BasePictureSerializer = PmdPictureSerializer()
    key_value_serializer: BaseKeyValueSerializer = PmdKeyValueSerializer()
    form_serializer: BaseFormSerializer = PmdFormSerializer()
    fallback_serializer: BaseFallbackSerializer = PmdFallbackSerializer()

    list_serializer: BaseListSerializer = PmdListSerializer()
    inline_serializer: BaseInlineSerializer = PmdInlineSerializer()

    meta_serializer: BaseMetaSerializer | None = PmdMetaSerializer()
    annotation_serializer: BaseAnnotationSerializer = PmdAnnotationSerializer()

    params: PmdParams = PmdParams()

    hoist_decoration_whitespace: ClassVar[bool] = True

    @cached_property
    def _satellites_of_some_item(self) -> set[str]:
        return self._captions_of_some_item | self._footnotes_of_some_item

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
        my_visited = visited if visited is not None else set()
        my_kwargs = {**self.params.model_dump(), **kwargs}
        node = item if item is not None else self.doc.body
        is_body = node.self_ref == self.doc.body.self_ref
        if is_body and node.self_ref in my_visited:
            return _merge_results("")
        my_visited.add(node.self_ref)
        if is_body:
            return self._wrap_in_container(self._serialize_body(**my_kwargs), **my_kwargs)
        if isinstance(node, _PageBreakNode):
            return _PageBreakSerResult(text=self._create_page_break(node=node), node=node)
        if not self.params.merge_with_patch(patch=kwargs).include_non_meta:
            return _merge_results("")
        if isinstance(node, TextItem) and (
            node.self_ref in self._satellites_of_some_item or node.self_ref in self.get_excluded_refs(**kwargs)
        ):
            return _merge_results("")

        result = self._serialize_node(
            node,
            list_level=list_level,
            is_inline_scope=is_inline_scope,
            visited=my_visited,
            **my_kwargs,
        )
        return result if is_inline_scope or result.text.strip() else _merge_results("")

    def _serialize_node(self, node: NodeItem, **kwargs: Any) -> SerializationResult:
        shared: dict[str, Any] = {"doc_serializer": self, "doc": self.doc, **kwargs}
        if isinstance(node, ListGroup):
            return self.list_serializer.serialize(item=node, **shared)
        if isinstance(node, InlineGroup):
            return self.inline_serializer.serialize(item=node, **shared)
        if isinstance(node, TextItem):
            return self.text_serializer.serialize(item=node, **shared)
        if isinstance(node, TableItem):
            return self.table_serializer.serialize(item=node, **shared)
        if isinstance(node, PictureItem):
            return self.picture_serializer.serialize(item=node, **shared)
        if isinstance(node, KeyValueItem):
            return self.key_value_serializer.serialize(item=node, **shared)
        if isinstance(node, FormItem):
            return self.form_serializer.serialize(item=node, **shared)
        return self.fallback_serializer.serialize(item=node, **shared)

    @override
    def serialize_doc(
        self,
        *,
        parts: list[SerializationResult],
        **kwargs: Any,
    ) -> SerializationResult:
        return _block_result(parts)

    def _wrap_in_container(self, body: SerializationResult, **kwargs: Any) -> SerializationResult:
        title = self._document_title(**kwargs)
        meta = self.serialize_meta(item=self.doc.body, **kwargs).text
        lines = ["%PMD-0.1", "%PMD:meta"]
        lines.extend(entry for entry in (f"title: {title}" if title else "", meta) if entry)
        lines.append("%PMD:body")
        if body.text:
            lines.append(body.text)
        if isinstance(body, PmdSerializationResult):
            for asset in body.assets:
                lines.extend([f"%PMD:asset {asset.id} {asset.media_type} base64", asset.data])
            if body.form_entries:
                lines.append("%PMD:form")
                lines.extend(f"{name}: {value}" for name, value in body.form_entries.items())
        lines.append("%PMD:end\n")
        return _merge_results("\n".join(lines), [body])

    def _document_title(self, **kwargs: Any) -> str:
        params = self.params.merge_with_patch(patch=kwargs)
        excluded_refs = self.get_excluded_refs(**kwargs)
        for node, _ in self.doc.iterate_items(included_content_layers=params.layers):
            if isinstance(node, TitleItem) and node.self_ref not in excluded_refs:
                if title := _plain_text(_runs_of(self.serialize(item=node, is_inline_scope=True, **kwargs))):
                    return title
        return _single_line(self.doc.name)

    def _satellite_result(self, item: TextItem, **kwargs: Any) -> SerializationResult:
        visited = {item.self_ref}
        own = self.text_serializer.serialize(
            item=item,
            doc_serializer=self,
            doc=self.doc,
            is_inline_scope=True,
            visited=visited,
            **{**self.params.model_dump(), **kwargs},
        )
        parts = [own, *self.get_parts(item=item, is_inline_scope=True, visited=visited, **kwargs)]
        return _inline_result(_join_runs(_runs_of(part) for part in parts), parts)

    def _satellite_results(
        self, refs: Iterable[Any], label: DocItemLabel, params: CommonParams, **kwargs: Any
    ) -> list[SerializationResult]:
        if label not in params.labels:
            return []
        own_kwargs = {name: value for name, value in kwargs.items() if name not in _SCOPE_ARGUMENTS}
        excluded_refs = self.get_excluded_refs(**own_kwargs)
        nodes = [ref.resolve(self.doc) for ref in refs]
        return [
            self._satellite_result(node, **own_kwargs)
            for node in nodes
            if isinstance(node, TextItem) and node.content_layer in params.layers and node.self_ref not in excluded_refs
        ]

    @override
    def serialize_captions(self, item: FloatingItem, **kwargs: Any) -> SerializationResult:
        params = self.params.merge_with_patch(patch=kwargs)
        results = self._satellite_results(item.captions, DocItemLabel.CAPTION, params, **kwargs)
        runs = _join_runs((_runs_of(result) for result in results), params.caption_delim)
        return _merge_results(_render_single_paragraph(runs), results, runs=runs)

    @override
    def serialize_footnotes(self, item: FloatingItem, **kwargs: Any) -> SerializationResult:
        params = self.params.merge_with_patch(patch=kwargs)
        results = self._satellite_results(item.footnotes, DocItemLabel.FOOTNOTE, params, **kwargs)
        runs = _join_runs(_runs_of(result) for result in results)
        return _merge_results("\n\n".join(result.text for result in results if result.text), results, runs=runs)

    @override
    def post_process(
        self,
        text: str,
        *,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | PurePath | None = None,
        **kwargs: Any,
    ) -> str:
        params = self.params.merge_with_patch(patch=kwargs)
        runs = _decorate_runs([PmdRun(text=_clean(text))], formatting=formatting, hyperlink=hyperlink, params=params)
        return _render_paragraphs(runs)

    @override
    def serialize_bold(self, text: str, **kwargs: Any) -> str:
        return f"**{text}**"

    @override
    def serialize_italic(self, text: str, **kwargs: Any) -> str:
        return f"*{text}*"

    @override
    def serialize_hyperlink(self, text: str, hyperlink: AnyUrl | PurePath, **kwargs: Any) -> str:
        target = _link_target(hyperlink)
        return f"[{text}]({target})" if target else text

    @override
    def requires_page_break(self) -> bool:
        return self.params.include_page_breaks

    @override
    def _create_page_break(self, node: _PageBreakNode) -> str:
        return _PAGE_BREAK
