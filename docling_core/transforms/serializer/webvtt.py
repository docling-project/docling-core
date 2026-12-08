"""Define classes for WebVTT serialization."""

import logging
import re
from itertools import pairwise
from pathlib import Path, PurePath
from typing import Annotated, Any, cast, get_args

from pydantic import AnyUrl, BaseModel, Field, PrivateAttr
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
    create_ser_result,
)
from docling_core.types.doc.document import (
    ContentLayer,
    DocItem,
    DocItemLabel,
    DoclingDocument,
    Formatting,
    FormItem,
    InlineGroup,
    KeyValueItem,
    ListGroup,
    NodeItem,
    PictureItem,
    TableItem,
    TextItem,
    TitleItem,
    TrackSource,
)
from docling_core.types.doc.webvtt import (
    START_TAG_NAMES,
    WebVTTCueBlock,
    WebVTTCueSpanStartTag,
    WebVTTCueSpanStartTagAnnotated,
    WebVTTCueTimings,
    WebVTTFile,
    WebVTTLineTerminator,
    WebVTTTimestamp,
    _escape,
)

_logger = logging.getLogger(__name__)


def _remove_consecutive_pairs(text: str) -> str:
    """Remove one pass of consecutive start/end tag pairs.

    This function looks for patterns like </tag><tag> where the tags are identical
    and removes them. It handles two cases:
    1. Direct adjacent tags with content: <tag>content</tag>whitespace<tag>
    2. Tags with other tags in between: </tag><othertag><tag>

    Args:
        text: Input string

    Returns:
        String with one pass of consecutive pairs removed
    """
    # Pattern 1: Direct adjacent tags </tag><tag> with same classes and annotations
    pattern1 = re.compile(
        r"<([bciuv]|lang)((?:\.\w+)*)(?:\s+([^>]+))?>"  # Opening tag: capture tag, classes, annotation
        r"((?:(?!</\1>).)*?)"  # Content (non-greedy, not containing the closing tag)
        r"</\1>"  # Closing tag
        r"(\s*)"  # Capture whitespace between tags (including newlines)
        r"<\1((?:\.\w+)*)(?:\s+([^>]+))?>"  # Next opening tag: capture classes and annotation
    )

    def replacer1(match: re.Match[str]) -> str:
        tag = match.group(1)
        classes1 = match.group(2) or ""
        anno1 = match.group(3) or ""
        content = match.group(4)
        whitespace = match.group(5)  # Whitespace between tags
        classes2 = match.group(6) or ""
        anno2 = match.group(7) or ""

        # Only merge if classes and annotations match
        if classes1 == classes2 and anno1 == anno2:
            # Merge: remove the closing and opening tags, but keep the whitespace
            return f"<{tag}{classes1}{' ' + anno1 if anno1 else ''}>{content}{whitespace}"
        else:
            # Don't merge - return original
            return match.group(0)

    # Pattern 2: Tags with other tags in between </tag><othertag><tag>
    # This removes redundant </tag> and <tag> when there's another tag in between
    pattern2 = re.compile(
        r"</([bciuv]|lang)>"  # Closing tag
        r"(<[^>]+>)"  # Any other tag in between
        r"<\1(?:\.\w+)*(?:\s+[^>]+)?>"  # Same opening tag (with any classes/annotations)
    )

    def replacer2(match: re.Match[str]) -> str:
        # Just keep the middle tag, remove the closing and opening of the same type
        return match.group(2)

    result = pattern1.sub(replacer1, text)
    result = pattern2.sub(replacer2, result)

    return result


def _is_track_cue(item: TextItem) -> bool:
    """Whether a text is a track cue: its first source is a track source."""
    return bool(item.source) and isinstance(item.source[0], TrackSource)


def _is_timed_cue(item: TextItem) -> bool:
    """Whether a text is a timed track cue, which WebVTT can hold."""
    return bool(item.text) and _is_track_cue(item) and item.source[0].start_time is not None


def _has_cue_text(item: TextItem, doc: DoclingDocument) -> bool:
    """Whether a cue carries text: its own, or that of the inline runs of a formatted turn."""
    if item.text:
        return True
    return any(
        isinstance(child, InlineGroup) and bool(child.children) for child in (ref.resolve(doc) for ref in item.children)
    )


def _is_untimed_cue(item: TextItem, doc: DoclingDocument) -> bool:
    """Whether a cue carries text but has no timing, so WebVTT cannot hold it."""
    return _is_track_cue(item) and item.source[0].start_time is None and _has_cue_text(item, doc)


def _cue_timings(start_time: float, end_time: float) -> WebVTTCueTimings:
    """Build the cue timings of a track segment, keeping the cue representable.

    ``WebVTTCueTimings`` rejects a zero-length cue. A ``TrackSource`` can be an
    instant, and a WebVTT timestamp only carries milliseconds, so rounding can also
    collapse a sub-millisecond cue. Keep such a cue visible by extending its end by
    the smallest representable step, instead of raising while serializing the whole
    document.
    """
    start = WebVTTTimestamp.from_seconds(start_time)
    end = WebVTTTimestamp.from_seconds(end_time)
    if end <= start:
        end = WebVTTTimestamp.from_seconds(start.seconds + 0.001)
        if end_time > start_time:  # an instant is expected to need this
            _logger.warning(
                f"Track segment {start_time}..{end_time} collapses onto {start} at WebVTT "
                f"millisecond precision, extending the cue end to {end}"
            )
    return WebVTTCueTimings(start=start, end=end)


class WebVTTParams(CommonParams):
    """Serialization parameters for the Web Video Text Tracks (WebVTT) format."""

    layers: set[ContentLayer] = {ContentLayer.BODY}
    omit_hours_if_zero: Annotated[bool, Field(description="If True, omit hours when they are 0 in the timings.")] = (
        False
    )
    omit_voice_end: Annotated[
        bool,
        Field(
            description=(
                "If True and cue blocks have a WebVTT cue voice span as the only component, omit the voice end tag for"
                " brevity."
            )
        ),
    ] = False


class WebVTTTextSerializer(BaseModel, BaseTextSerializer):
    """Text serializer to Web Video Text Tracks (WebVTT) format."""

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
        """Serializes the passed item."""
        # Handle TitleItem specially - it doesn't have provenance but we need its text
        if isinstance(item, TitleItem):
            return create_ser_result(text=item.text, span_source=item)

        # Only process items with a timed TrackSource (WebVTT cues)
        if not _is_timed_cue(item):
            if _is_untimed_cue(item, doc) and isinstance(doc_serializer, WebVTTDocSerializer):
                # a cue without timing is left out of this pass, which reports how many were
                doc_serializer._note_untimed_cue()
            return create_ser_result()

        # Apply post-processing here: formatting and voice.
        # If the TextItem is part of an InlineGroup, we need to further post-process it within the group context.
        source: TrackSource = item.source[0]
        # Escape the text, so that the cue parser reads it back literally.
        text: str = doc_serializer.post_process(
            text=_escape(item.text, "<"),
            formatting=item.formatting,
            **{**kwargs, "voice": source.voice},
        )
        if is_inline_scope:
            # Iteratively remove unnecessary consecutive tag pairs until no more changes
            prev_text: str | None = None
            while prev_text != text:
                prev_text = text
                text = _remove_consecutive_pairs(text)

        return create_ser_result(text=text, span_source=item)


class _WebVTTTableSerializer(BaseTableSerializer):
    """No-op for WebVTT output (not represented)."""

    @override
    def serialize(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        _ = (item, doc_serializer, doc, kwargs)
        return create_ser_result()


class _WebVTTPictureSerializer(BasePictureSerializer):
    """No-op for WebVTT output (not represented)."""

    @override
    def serialize(
        self,
        *,
        item: PictureItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        _ = (item, doc_serializer, doc, kwargs)
        return create_ser_result()


class _WebVTTKeyValueSerializer(BaseKeyValueSerializer):
    """No-op for WebVTT output (not represented)."""

    @override
    def serialize(
        self,
        *,
        item: KeyValueItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        _ = (item, doc_serializer, doc, kwargs)
        return create_ser_result()


class _WebVTTFormSerializer(BaseFormSerializer):
    """No-op for WebVTT output (not represented)."""

    @override
    def serialize(
        self,
        *,
        item: FormItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        _ = (item, doc_serializer, doc, kwargs)
        return create_ser_result()


class _WebVTTFallbackSerializer(BaseFallbackSerializer):
    """No-op for WebVTT output (not represented)."""

    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        _ = (item, doc_serializer, doc, kwargs)
        return create_ser_result()


class _WebVTTListSerializer(BaseModel, BaseListSerializer):
    """No-op for WebVTT output (not represented)."""

    @override
    def serialize(
        self,
        *,
        item: ListGroup,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        list_level: int = 0,
        is_inline_scope: bool = False,
        **kwargs: Any,
    ) -> SerializationResult:
        _ = (doc, list_level, is_inline_scope, item, doc_serializer, kwargs)
        return create_ser_result()


class WebVTTInlineSerializer(BaseInlineSerializer):
    """Inline group serializer to Web Video Text Tracks (WebVTT) format."""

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
        """Serializes an inline group to WebVTT format."""
        _ = doc
        my_visited = visited if visited is not None else set()
        parts = doc_serializer.get_parts(
            item=item,
            list_level=list_level,
            is_inline_scope=True,
            visited=my_visited,
            **kwargs,
        )
        # Include all parts, even if text is empty or whitespace-only
        # Use 'is not None' instead of truthiness check to preserve whitespace
        text_res = "".join([p.text for p in parts if p.text is not None])

        # Apply tag normalization to the concatenated result
        # Iteratively remove consecutive pairs until no more changes
        prev_text = None
        while prev_text != text_res:
            prev_text = text_res
            text_res = _remove_consecutive_pairs(text_res)

        return create_ser_result(text=text_res, span_source=parts)


class _WebVTTMetaSerializer(BaseModel, BaseMetaSerializer):
    """No-op for WebVTT output (not represented)."""

    @override
    def serialize(
        self,
        *,
        item: NodeItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        _ = (doc, item, kwargs)
        return create_ser_result()


class _WebVTTAnnotationSerializer(BaseModel, BaseAnnotationSerializer):
    """No-op for WebVTT output (not represented)."""

    @override
    def serialize(
        self,
        *,
        item: DocItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        _ = (doc, item, kwargs)
        return create_ser_result()


class WebVTTDocSerializer(DocSerializer):
    """Document serializer to Web Video Text Tracks (WebVTT) format."""

    text_serializer: BaseTextSerializer = WebVTTTextSerializer()
    table_serializer: BaseTableSerializer = _WebVTTTableSerializer()
    picture_serializer: BasePictureSerializer = _WebVTTPictureSerializer()
    key_value_serializer: BaseKeyValueSerializer = _WebVTTKeyValueSerializer()
    form_serializer: BaseFormSerializer = _WebVTTFormSerializer()
    fallback_serializer: BaseFallbackSerializer = _WebVTTFallbackSerializer()
    list_serializer: BaseListSerializer = _WebVTTListSerializer()
    inline_serializer: BaseInlineSerializer = WebVTTInlineSerializer()
    meta_serializer: BaseMetaSerializer | None = _WebVTTMetaSerializer()
    annotation_serializer: BaseAnnotationSerializer = _WebVTTAnnotationSerializer()

    params: WebVTTParams = WebVTTParams()

    _untimed_cues: int = PrivateAttr(default=0)
    """Cues that the current pass leaves out for lack of timing."""

    @override
    def _serialize_body(self, **kwargs: Any) -> SerializationResult:
        """Serialize the document body, starting from an empty count of cues left out.

        This is the single entry point of a whole-document pass, so discarding the count here keeps
        each pass independent of earlier ones.
        """
        self._untimed_cues = 0
        return super()._serialize_body(**kwargs)

    def _note_untimed_cue(self) -> None:
        """Count a cue that the current pass leaves out for lack of timing."""
        self._untimed_cues += 1

    @override
    def requires_page_break(self) -> bool:
        """Whether to add page breaks.

        WebVTT format does not support page breaks.
        """
        return False

    @override
    def serialize_bold(self, text: str, **kwargs) -> str:
        """Apply WebVTT-specific bold serialization."""
        return self.serialize_cue_span(text=text, tag="b")

    @override
    def serialize_italic(self, text: str, **kwargs) -> str:
        """Apply WebVTT-specific italic serialization."""
        return self.serialize_cue_span(text=text, tag="i")

    @override
    def serialize_underline(self, text: str, **kwargs) -> str:
        """Apply WebVTT-specific underline serialization."""
        return self.serialize_cue_span(text=text, tag="u")

    def serialize_cue_span(
        self,
        text: str,
        tag: START_TAG_NAMES,
        anno: str | None = None,
    ) -> str:
        """Apply serialization to a WebVTT cue span.

        Currently, only b, i, u, and v tags are supported.
        """
        start_tag: WebVTTCueSpanStartTag
        if tag in {"b", "i", "u"}:
            start_tag = WebVTTCueSpanStartTag(name=tag)
        elif tag in {"v"}:
            if not anno:
                _logger.warning(f"Invalid {tag} cue span without annotation: {text}")
                return text
            else:
                # The annotation is unescaped on validation, so it must be escaped to stay literal.
                start_tag = WebVTTCueSpanStartTagAnnotated(name=tag, annotation=_escape(anno, ">"))
        else:
            return text

        res: str = f"{start_tag}{text}</{tag}>"
        return res

    @staticmethod
    def _extract_classes(classes: list[str]) -> dict[str, list[str]]:
        """Extract tag and values from provenance classes.

        Args:
            classes: The classes from a TrackSource object.

        Returns:
            Map of tag to class values.
        """
        res: dict[str, list[str]] = {}
        for item in classes or []:
            for prefix in get_args(START_TAG_NAMES):
                if item == prefix:
                    res[prefix] = []
                    break
                elif item.startswith(prefix + "."):
                    cls_str: str = item[len(prefix) + 1 :]
                    res[prefix] = cls_str.split(".")
                    break
        return res

    @override
    def serialize_doc(
        self,
        *,
        parts: list[SerializationResult],
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize a document out of its parts."""
        title: str | None = None

        timings: WebVTTCueTimings | None = None
        id: str | None = None
        text: str = ""
        cue_blocks: list[WebVTTCueBlock] = []
        for part in parts:
            if not part.text or not part.spans:
                continue

            # Get the doc item from the first span
            doc_item: DocItem = part.spans[0].item

            # Handle title items (check both TitleItem type and label)
            if isinstance(doc_item, TitleItem) or (
                isinstance(doc_item, TextItem) and doc_item.label == DocItemLabel.TITLE
            ):
                title = part.text
                continue
            if isinstance(doc_item, InlineGroup) and doc_item.children:
                doc_item = doc_item.children[0].resolve(doc=self.doc)
            if isinstance(doc_item, TextItem) and _is_timed_cue(doc_item):
                prov: TrackSource = doc_item.source[0]
                start_time, end_time = cast(float, prov.start_time), cast(float, prov.end_time)
                # WebVTT needs a cue to end after it starts: an instant lasts 1 ms
                end_time = end_time if end_time > start_time else start_time + 0.001
                if (
                    prov.identifier == id
                    and timings
                    and timings.start.seconds == start_time
                    and timings.end.seconds == end_time
                ):
                    # When combining items with same timing, add newline and merge consecutive tags
                    combined = text.rstrip() + WebVTTLineTerminator.LF.value + part.text
                    # Use _remove_consecutive_pairs to merge tags like </v>\n<v Speaker A>
                    # Iteratively remove consecutive pairs until no more changes
                    prev_combined = None
                    while prev_combined != combined:
                        prev_combined = combined
                        combined = _remove_consecutive_pairs(combined)
                    text = combined + WebVTTLineTerminator.LF.value
                else:
                    if text:
                        cue_blocks.append(WebVTTCueBlock.parse(text))
                    timings = _cue_timings(start_time, cast(float, prov.end_time))
                    id = prov.identifier
                    text = (
                        f"{id + WebVTTLineTerminator.LF.value if id else ''}{timings}"
                        f"{WebVTTLineTerminator.LF.value}{part.text}"
                        f"{WebVTTLineTerminator.LF.value}"
                    )
        if text:
            cue_blocks.append(WebVTTCueBlock.parse(text))
        # A track need not be in time order, but WebVTT cues must be. Reordering them would not
        # keep the document, so a track out of order cannot be exported.
        for previous, block in pairwise(cue_blocks):
            if block.timings.start < previous.timings.start:
                raise ValueError(
                    f"Cannot export to WebVTT cues out of order of start time: the cue at {block.timings.start} "
                    f"({''.join(str(span) for span in block.payload)!r}) comes after the cue at "
                    f"{previous.timings.start}"
                )
        # Cues without timing have no WebVTT counterpart: the pass counts the ones it leaves out.
        if self._untimed_cues:
            _logger.warning(f"{self._untimed_cues} track cue(s) without timing are not exported to WebVTT")

        webvtt_file = WebVTTFile(title=title, cue_blocks=cue_blocks)
        content = webvtt_file.format(
            omit_hours_if_zero=self.params.omit_hours_if_zero, omit_voice_end=self.params.omit_voice_end
        )
        return create_ser_result(text=content, span_source=parts)

    def post_process(
        self,
        text: str,
        *,
        formatting: Formatting | None = None,
        hyperlink: AnyUrl | PurePath | None = None,
        voice: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Apply some text post-processing steps by adding formatting tags.

        The order of the formatting tags is determined by this function and `DocSerializer.post_process`,
        from the innermost to the outermost:
            1. underline (<u>)
            2. italic (<i>)
            3. bold (<b>)
            4. voice (<v>)
        """
        res: str = text

        res = super().post_process(text=res, formatting=formatting, **kwargs)

        if voice:
            res = self.serialize_cue_span(text=res, tag="v", anno=voice)

        return res
