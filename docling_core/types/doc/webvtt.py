"""Models for the Docling's adoption of Web Video Text Tracks format."""

import html
import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from functools import total_ordering
from itertools import pairwise
from typing import Annotated, ClassVar, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.types import StringConstraints
from typing_extensions import Self, override

# The named escapes written back out (W3C WebVTT 1, 6.3): only the character that
# would end the construct. Reading accepts every HTML character reference (6.4).
_ESCAPE_NAMES: dict[str, str] = {"<": "lt", ">": "gt"}


def _unescape(value: str, what: str) -> str:
    """Resolve the HTML character references in cue text or an annotation.

    A reference to a line terminator is rejected, since the value would be
    written back across two lines.
    """
    value = html.unescape(value)
    if any(ch in value for ch in {"\n", "\r"}):
        raise ValueError(f"{what} contains a character reference for a line terminator")
    return value


def _escape(value: str, terminator: str) -> str:
    """Escape the characters that cannot be written literally in a construct.

    ``&`` always has to be escaped, or it would open an escape sequence on the
    way back in, and it is replaced first so the second pass cannot double up.
    ``terminator`` is the character that would otherwise end the construct being
    written: ``<`` in cue text, ``>`` in an annotation. The other three escapes
    are optional, so the literal character is kept and a file that never used
    them round-trips unchanged.
    """
    escaped = value.replace("&", "&amp;")
    return escaped.replace(terminator, f"&{_ESCAPE_NAMES[terminator]};")


_TIMESTAMP_PATTERN_STR: str = r"(?:(\d{2,}):)?([0-5]\d):([0-5]\d)\.(\d{3})"
START_TAG_NAMES = Literal["c", "b", "i", "u", "v", "lang", "ruby", "rt"]


class WebVTTLineTerminator(str, Enum):
    """WebVTT line terminator."""

    CRLF = "\r\n"
    LF = "\n"
    CR = "\r"


WebVTTCueIdentifier = Annotated[str, StringConstraints(strict=True, pattern=r"^(?!.*-->)[^\n\r]+$")]


@total_ordering
class WebVTTTimestamp(BaseModel):
    """WebVTT timestamp.

    The timestamp is a string consisting of the following components in the given order:

    - hours (optional, required if non-zero): two or more digits
    - minutes: two digits between 0 and 59
    - a colon character (:)
    - seconds: two digits between 0 and 59
    - a full stop character (.)
    - thousandths of a second: three digits

    A WebVTT timestamp is always interpreted relative to the current playback position
    of the media data that the WebVTT file is to be synchronized with.
    """

    model_config = ConfigDict(regex_engine="python-re")

    raw: Annotated[
        str,
        Field(description="A representation of the WebVTT Timestamp as a single string"),
    ]

    _pattern: ClassVar[re.Pattern] = re.compile(r"^" + _TIMESTAMP_PATTERN_STR + r"$")
    _hours: int
    _minutes: int
    _seconds: int
    _millis: int

    @model_validator(mode="after")
    def validate_raw(self) -> Self:
        """Validate the WebVTT timestamp as a string."""
        m = self._pattern.match(self.raw)
        if not m:
            raise ValueError(f"Invalid WebVTT timestamp format: {self.raw}")
        self._hours = int(m.group(1)) if m.group(1) else 0
        self._minutes = int(m.group(2))
        self._seconds = int(m.group(3))
        self._millis = int(m.group(4))

        if self._minutes < 0 or self._minutes > 59:
            raise ValueError("Minutes must be between 0 and 59")
        if self._seconds < 0 or self._seconds > 59:
            raise ValueError("Seconds must be between 0 and 59")

        return self

    @property
    def seconds(self) -> float:
        """A representation of the WebVTT Timestamp in seconds."""
        return self._hours * 3600 + self._minutes * 60 + self._seconds + self._millis / 1000.0

    @classmethod
    def from_seconds(cls, seconds: float) -> Self:
        """Create a WebVTT timestamp from seconds.

        Args:
            seconds: The time in seconds (can include fractional seconds for milliseconds).

        Returns:
            A WebVTT timestamp instance.
        """
        total_millis = round(seconds * 1000)
        hours, rest = divmod(total_millis, 3_600_000)
        minutes, rest = divmod(rest, 60_000)
        secs, millis = divmod(rest, 1_000)

        return cls(raw=f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}")

    def __eq__(self, other: object) -> bool:
        """Two timestamps are equal if their total number of seconds is equal."""
        if not isinstance(other, WebVTTTimestamp):
            return NotImplemented
        return self.seconds == other.seconds

    def __lt__(self, other: "WebVTTTimestamp") -> bool:
        """Return True if this timestamp occurs before `other`."""
        if not isinstance(other, WebVTTTimestamp):
            return NotImplemented
        return self.seconds < other.seconds

    def format(self, omit_hours_if_zero: bool = False) -> str:
        """Format the timestamp as a string.

        Args:
            omit_hours_if_zero: If True, omit hours when they are 0.

        Returns:
            Formatted timestamp string.
        """
        if omit_hours_if_zero and self._hours == 0:
            return f"{self._minutes:02d}:{self._seconds:02d}.{self._millis:03d}"
        return self.raw

    @override
    def __str__(self) -> str:
        """Return a string representation of a WebVTT timestamp.

        Always returns the full timestamp format including hours (HH:MM:SS.mmm),
        even when hours are zero. Use `format(omit_hours_if_zero=True)` to get
        a shorter representation (MM:SS.mmm) when hours are zero.
        """
        return self.raw


class WebVTTCueTimings(BaseModel):
    """WebVTT cue timings."""

    start: Annotated[WebVTTTimestamp, Field(description="Start time offset of the cue")]
    end: Annotated[WebVTTTimestamp, Field(description="End time offset of the cue")]

    @model_validator(mode="after")
    def check_order(self) -> Self:
        """Ensure start timestamp is less than end timestamp."""
        if self.start and self.end:
            if self.end <= self.start:
                raise ValueError("End timestamp must be greater than start timestamp")
        return self

    def format(self, omit_hours_if_zero: bool = False) -> str:
        """Format the cue timings as a string.

        Args:
            omit_hours_if_zero: If True, omit hours when they are 0 in both timestamps.

        Returns:
            Formatted cue timings string in the format "start --> end".
        """
        start_str = self.start.format(omit_hours_if_zero=omit_hours_if_zero)
        end_str = self.end.format(omit_hours_if_zero=omit_hours_if_zero)
        return f"{start_str} --> {end_str}"

    @override
    def __str__(self) -> str:
        """Return a string representation of the cue timings.

        Always returns the full format including hours (HH:MM:SS.mmm --> HH:MM:SS.mmm),
        even when hours are zero. Use `format(omit_hours_if_zero=True)` to get
        a shorter representation when hours are zero.
        """
        return f"{self.start} --> {self.end}"


class WebVTTCueTextSpan(BaseModel):
    """WebVTT cue text span."""

    kind: Literal["text"] = "text"
    text: Annotated[str, Field(description="The cue text.")]

    @field_validator("text", mode="after")
    @classmethod
    def is_valid_text(cls, value: str) -> str:
        """Validate cue text characters and resolve HTML character references, returning the decoded string."""
        if any(ch in value for ch in {"\n", "\r", "<"}):
            raise ValueError("Cue text contains invalid characters")
        if len(value) == 0:
            raise ValueError("Cue text cannot be empty")

        return _unescape(value, "Cue text")

    @override
    def __str__(self) -> str:
        """Return a string representation of the cue text span."""
        return _escape(self.text, "<")


class WebVTTCueComponentWithTerminator(BaseModel):
    """WebVTT caption or subtitle cue component optionally with a line terminator."""

    component: "WebVTTCueComponent"
    terminator: WebVTTLineTerminator | None = None

    @override
    def __str__(self) -> str:
        """Return a string representation of the cue component with terminator."""
        return f"{self.component}{self.terminator.value if self.terminator else ''}"


class WebVTTCueInternalText(BaseModel):
    """WebVTT cue internal text."""

    terminator: WebVTTLineTerminator | None = None
    components: Annotated[
        list[WebVTTCueComponentWithTerminator],
        Field(description=("WebVTT caption or subtitle cue components representing the cue internal text")),
    ] = []

    @override
    def __str__(self) -> str:
        """Return a string representation of the cue internal text."""
        cue_str = f"{self.terminator.value if self.terminator else ''}{''.join(str(span) for span in self.components)}"
        return cue_str


class WebVTTCueSpanStartTag(BaseModel):
    """WebVTT cue span start tag."""

    name: Annotated[START_TAG_NAMES, Field(description="The tag name")]
    classes: Annotated[
        list[str] | None,
        Field(description="List of classes representing the cue span's significance"),
    ] = None

    @field_validator("classes", mode="after")
    @classmethod
    def validate_classes(cls, value: list[str] | None) -> list[str] | None:
        """Validate cue span start tag classes."""
        for item in value or []:
            if any(ch in item for ch in {"\t", "\n", "\r", " ", "&", "<", ">", "."}):
                raise ValueError("A cue span start tag class contains invalid characters")
            if not item:
                raise ValueError("A cue span start tag class cannot be empty")
        return value

    def _get_name_with_classes(self) -> str:
        """Return the name of the cue span start tag with classes."""
        return f"{self.name}.{'.'.join(self.classes)}" if self.classes else self.name

    @override
    def __str__(self) -> str:
        """Return a string representation of the cue span start tag."""
        return f"<{self._get_name_with_classes()}>"


class WebVTTCueSpanStartTagAnnotated(WebVTTCueSpanStartTag):
    """WebVTT cue span start tag requiring an annotation."""

    annotation: Annotated[str, Field(description="Cue span start tag annotation")]

    @field_validator("annotation", mode="after")
    @classmethod
    def is_valid_annotation(cls, value: str) -> str:
        """Ensure annotation contains only permitted characters and resolve its character references."""
        if any(ch in value for ch in {"\n", "\r", ">"}):
            raise ValueError("Annotation contains invalid characters")
        if len(value) == 0:
            raise ValueError("Annotation cannot be empty")

        return _unescape(value, "Annotation")

    @override
    def __str__(self) -> str:
        """Return a string representation of the cue span start tag."""
        return f"<{self._get_name_with_classes()} {_escape(self.annotation, '>')}>"


class WebVTTCueLanguageSpanStartTag(WebVTTCueSpanStartTagAnnotated):
    """WebVTT cue language span start tag."""

    _pattern: ClassVar[re.Pattern] = re.compile(r"^[a-zA-Z]{2,3}(-[a-zA-Z0-9]{2,8})*$", re.IGNORECASE)

    name: Literal["lang"] = Field("lang", description="The tag name")

    @classmethod
    def is_language_tag(cls, value: str) -> bool:
        """Return whether the value is in BCP 47 language tag format."""
        return cls._pattern.match(value) is not None

    @field_validator("annotation", mode="after")
    @classmethod
    @override
    def is_valid_annotation(cls, value: str) -> str:
        """Ensure that the language annotation is in BCP 47 language tag format."""
        if cls.is_language_tag(value):
            return value
        else:
            raise ValueError("Annotation should be in BCP 47 language tag format")


class WebVTTCueComponentBase(BaseModel):
    """WebVTT caption or subtitle cue component.

    All the WebVTT caption or subtitle cue components are represented by this class
    except the WebVTT cue text span, which requires different definitions.
    """

    kind: START_TAG_NAMES
    start_tag: WebVTTCueSpanStartTag
    internal_text: WebVTTCueInternalText

    @model_validator(mode="after")
    def check_tag_names_match(self) -> Self:
        """Ensure that the start tag name matches this cue component type."""
        if self.kind != self.start_tag.name:
            raise ValueError("The tag name of this cue component should be {self.kind}")
        return self

    @override
    def __str__(self) -> str:
        """Return a string representation of the cue component."""
        return f"{self.start_tag}{self.internal_text}</{self.start_tag.name}>"


class WebVTTCueVoiceSpan(WebVTTCueComponentBase):
    """WebVTT cue voice span associated with a specific voice."""

    kind: Literal["v"] = "v"
    start_tag: WebVTTCueSpanStartTagAnnotated


class WebVTTCueClassSpan(WebVTTCueComponentBase):
    """WebVTT cue class span.

    It represents a span of text and it is used to annotate parts of the cue with
    applicable classes without implying further meaning (such as italics or bold).
    """

    kind: Literal["c"] = "c"
    start_tag: WebVTTCueSpanStartTag = WebVTTCueSpanStartTag(name="c")


class WebVTTCueItalicSpan(WebVTTCueComponentBase):
    """WebVTT cue italic span representing a span of italic text."""

    kind: Literal["i"] = "i"
    start_tag: WebVTTCueSpanStartTag = WebVTTCueSpanStartTag(name="i")


class WebVTTCueBoldSpan(WebVTTCueComponentBase):
    """WebVTT cue bold span representing a span of bold text."""

    kind: Literal["b"] = "b"
    start_tag: WebVTTCueSpanStartTag = WebVTTCueSpanStartTag(name="b")


class WebVTTCueUnderlineSpan(WebVTTCueComponentBase):
    """WebVTT cue underline span representing a span of underline text."""

    kind: Literal["u"] = "u"
    start_tag: WebVTTCueSpanStartTag = WebVTTCueSpanStartTag(name="u")


class WebVTTCueLanguageSpan(WebVTTCueComponentBase):
    """WebVTT cue language span.

    It represents a span of text and it is used to annotate parts of the cue where the
    applicable language might be different than the surrounding text's, without
    implying further meaning (such as italics or bold).
    """

    kind: Literal["lang"] = "lang"
    start_tag: WebVTTCueLanguageSpanStartTag


class WebVTTCueRubySpan(WebVTTCueComponentBase):
    """WebVTT cue ruby span representing a ruby annotation.

    Its internal text holds the ruby base components, with each annotation
    represented as a WebVTT cue ruby text span.
    """

    kind: Literal["ruby"] = "ruby"
    start_tag: WebVTTCueSpanStartTag = WebVTTCueSpanStartTag(name="ruby")


class WebVTTCueRubyTextSpan(WebVTTCueComponentBase):
    """WebVTT cue ruby text span representing the annotation of a ruby base."""

    kind: Literal["rt"] = "rt"
    start_tag: WebVTTCueSpanStartTag = WebVTTCueSpanStartTag(name="rt")


WebVTTCueComponent = Annotated[
    WebVTTCueTextSpan
    | WebVTTCueClassSpan
    | WebVTTCueItalicSpan
    | WebVTTCueBoldSpan
    | WebVTTCueUnderlineSpan
    | WebVTTCueVoiceSpan
    | WebVTTCueLanguageSpan
    | WebVTTCueRubySpan
    | WebVTTCueRubyTextSpan,
    Field(
        discriminator="kind",
        description="The type of WebVTT caption or subtitle cue component.",
    ),
]


@dataclass
class _OpenSpan:
    """A WebVTT cue span whose start tag has been parsed and whose end tag has not been found yet.

    Attributes:
        tag: The start tag name.
        classes: The classes of the start tag, if any.
        annotation: The annotation of the start tag, if any.
        terminator: The line terminator that follows the start tag, if any.
    """

    tag: START_TAG_NAMES
    classes: list[str] | None = None
    annotation: str | None = None
    terminator: WebVTTLineTerminator | None = None

    @classmethod
    def from_match(cls, match: re.Match) -> Self:
        """Create an open cue span from a match of the cue span start tag pattern.

        Args:
            match: A match of `WebVTTCueBlock._pattern_tag` for a start tag.

        Returns:
            The open cue span.
        """
        classes = [c for c in match["class"].split(".") if c] if match["class"] else None
        return cls(tag=match["tag"], classes=classes, annotation=match["annotation"] or None)


class WebVTTCueBlock(BaseModel):
    """Model representing a WebVTT cue block.

    The optional WebVTT cue settings list is not supported.
    The cue payload is limited to the following spans: text, class, italic, bold,
    underline, voice, language, ruby, and ruby text. Other tags found in real-world
    files, such as `<font>` or an upper-case `<B>`, are removed and their text is
    kept.
    An end tag that does not match the innermost open span is ignored (WebVTT 1,
    6.4). Spans left open at the end of the cue are closed implicitly.
    """

    model_config = ConfigDict(regex_engine="python-re")

    identifier: Annotated[WebVTTCueIdentifier | None, Field(description="The WebVTT cue identifier")] = None
    timings: Annotated[WebVTTCueTimings, Field(description="The WebVTT cue timings")]
    payload: Annotated[
        list[WebVTTCueComponentWithTerminator],
        Field(description="The WebVTT caption or subtitle cue text"),
    ]

    # pattern of a WebVTT cue span start/end tag
    _pattern_tag: ClassVar[re.Pattern] = re.compile(
        r"<(?P<end>/?)"
        rf"(?P<tag>{'|'.join(get_args(START_TAG_NAMES))})"
        r"(?P<class>(?:\.[^\t\n\r &<>.]+)*)"
        r"(?:[ \t](?P<annotation>[^\n\r>]*))?>"
    )

    # pattern of a WebVTT cue timestamp tag (e.g. <00:00:01.500> or <00:01.500>)
    _pattern_cue_timestamp: ClassVar[re.Pattern] = re.compile(r"<" + _TIMESTAMP_PATTERN_STR + r">")

    # pattern of any start or end tag (e.g. <font color="yellow"> or </B>)
    _pattern_any_tag: ClassVar[re.Pattern] = re.compile(
        r"</?(?P<name>[a-zA-Z][^\t\n\r .&/<>]*)(?:[\t .&/][^\n\r<>]*)?>"
    )

    @field_validator("payload", mode="after")
    @classmethod
    def validate_payload(cls, payload):
        """Ensure that the cue payload contains valid text."""
        for voice in payload:
            if "-->" in str(voice):
                raise ValueError("Cue payload must not contain '-->'")
        return payload

    @staticmethod
    def _create_text_components(
        text: str,
    ) -> Iterator[WebVTTCueComponentWithTerminator]:
        text_list = text.split("\n")
        for idx, line in enumerate(text.split("\n")):
            terminator = WebVTTLineTerminator.LF if idx < len(text_list) - 1 or text.endswith("\n") else None
            if len(line) > 0:
                yield WebVTTCueComponentWithTerminator(
                    component=WebVTTCueTextSpan(text=line),
                    terminator=terminator,
                )

    @staticmethod
    def _create_span(
        start: _OpenSpan,
        children: list[WebVTTCueComponentWithTerminator],
    ) -> WebVTTCueComponent:
        """Create a WebVTT cue span component from parsed start tag metadata and child components.

        Args:
            start: The open cue span with the parsed start tag metadata.
            children: Child cue components contained within this span.

        Returns:
            The instantiated WebVTT cue span component.
        """
        tag = start.tag
        annotation = start.annotation
        classes = start.classes
        # A voice span needs a voice name and a language span a language tag. The cue text
        # parsing rules still keep the text of a `<v>` without a name or a `<lang>` without a
        # valid tag (e.g. `<lang en_US>`), so such a span is kept as a class span with its classes.
        if (tag == "v" and not (annotation and annotation.strip())) or (
            tag == "lang" and not (annotation and WebVTTCueLanguageSpanStartTag.is_language_tag(annotation.strip()))
        ):
            tag = "c"
            annotation = None
        st: WebVTTCueSpanStartTag
        if annotation and tag == "lang":
            st = WebVTTCueLanguageSpanStartTag(name=tag, classes=classes, annotation=annotation.strip())
        elif annotation:
            st = WebVTTCueSpanStartTagAnnotated(name=tag, classes=classes, annotation=annotation.strip())
        else:
            st = WebVTTCueSpanStartTag(name=tag, classes=classes)
        it = WebVTTCueInternalText(terminator=start.terminator, components=children)
        if tag == "c":
            return WebVTTCueClassSpan(start_tag=st, internal_text=it)
        if tag == "b":
            return WebVTTCueBoldSpan(start_tag=st, internal_text=it)
        if tag == "i":
            return WebVTTCueItalicSpan(start_tag=st, internal_text=it)
        if tag == "u":
            return WebVTTCueUnderlineSpan(start_tag=st, internal_text=it)
        if tag == "lang":
            return WebVTTCueLanguageSpan(start_tag=st, internal_text=it)
        if tag == "ruby":
            return WebVTTCueRubySpan(start_tag=st, internal_text=it)
        if tag == "rt":
            return WebVTTCueRubyTextSpan(start_tag=st, internal_text=it)
        return WebVTTCueVoiceSpan(start_tag=st, internal_text=it)

    @classmethod
    def _strip_unknown_tag(cls, match: re.Match) -> str:
        """Return a matched tag if it is a WebVTT cue span tag, otherwise an empty string.

        Args:
            match: A match of `_pattern_any_tag`.

        Returns:
            The original tag if it should be kept, or an empty string if it should be removed.
        """
        tag = match.group()
        if cls._pattern_tag.fullmatch(tag):
            return tag
        return ""

    @classmethod
    def parse(cls, raw: str) -> Self:
        """Parse a WebVTT cue block from a string.

        The cue text is kept as written, including the lines that hold only whitespace. Only the
        whitespace-only lines before the identifier or the cue timings, and the final line
        terminators, are ignored.

        Args:
            raw: The raw WebVTT cue block string.

        Returns:
            The parsed WebVTT cue block.
        """
        lines = re.split(r"\r\n|\r|\n", raw.rstrip("\r\n"))
        first = next((i for i, line in enumerate(lines) if line.strip()), len(lines))
        lines = lines[first:]
        if not lines:
            raise ValueError("Cue block must have at least one line")
        identifier: WebVTTCueIdentifier | None = None
        timing_line = lines[0]
        if "-->" not in timing_line and len(lines) > 1:
            identifier = timing_line
            timing_line = lines[1]
            cue_lines = lines[2:]
        else:
            cue_lines = lines[1:]

        if "-->" not in timing_line:
            raise ValueError("Cue block must contain WebVTT cue timings")

        start, end = [t.strip() for t in timing_line.split("-->")]
        end = re.split(" |\t", end)[0]  # ignore the cue settings list
        timings: WebVTTCueTimings = WebVTTCueTimings(start=WebVTTTimestamp(raw=start), end=WebVTTTimestamp(raw=end))
        cue_text = "\n".join(cue_lines)

        # Strip cue timestamp tags (e.g. <00:00:01.500>) — they carry no text content.
        cue_text = cls._pattern_cue_timestamp.sub("", cue_text)

        # Strip tags that are not WebVTT cue spans (e.g. <font>, <B>) and keep their text.
        cue_text = cls._pattern_any_tag.sub(cls._strip_unknown_tag, cue_text)

        stack: list[list[WebVTTCueComponentWithTerminator]] = [[]]
        tag_stack: list[_OpenSpan] = []

        def _close_top_span() -> None:
            children = stack.pop()
            closed = tag_stack.pop()
            stack[-1].append(WebVTTCueComponentWithTerminator(component=cls._create_span(closed, children)))

        def _add_text(text: str) -> None:
            components = stack[-1]
            if text.startswith("\n"):
                # A line break belongs to the component that just closed or, before any content, to the open span.
                if components:
                    if components[-1].terminator is None:
                        components[-1].terminator = WebVTTLineTerminator.LF
                elif tag_stack:
                    tag_stack[-1].terminator = WebVTTLineTerminator.LF
            components.extend(cls._create_text_components(text))

        pos = 0
        matches = list(cls._pattern_tag.finditer(cue_text))
        i = 0
        while i < len(matches):
            match = matches[i]
            if match.start() > pos:
                _add_text(cue_text[pos : match.start()])
            gps = {k: (v if v else None) for k, v in match.groupdict().items()}

            # Following WebVTT 1, 6.4, <rt> only applies directly inside <ruby>; otherwise its
            # start tag, and its end tag when no <rt> is open, are ignored. Any other end tag
            # that does not close the innermost open span is ignored as well.
            if not gps["end"]:
                if gps["tag"] != "rt" or (tag_stack and tag_stack[-1].tag == "ruby"):
                    tag_stack.append(_OpenSpan.from_match(match))
                    stack.append([])
            elif tag_stack:
                # The end tag of the last ruby text span may be omitted, so
                # </ruby> implicitly closes an open <rt> (WebVTT 1, 4.2.2).
                if gps["tag"] == "ruby" and tag_stack[-1].tag == "rt":
                    _close_top_span()
                if tag_stack[-1].tag == gps["tag"]:
                    _close_top_span()

            pos = match.end()
            i += 1

        if pos < len(cue_text):
            _add_text(cue_text[pos:])

        # Close any remaining unclosed spans at the end of the cue.
        while tag_stack:
            _close_top_span()

        return cls(
            identifier=identifier,
            timings=timings,
            payload=stack[0],
        )

    def format(self, omit_hours_if_zero: bool = False, omit_voice_end: bool = False) -> str:
        """Format the WebVTT cue block as a string.

        Args:
            omit_hours_if_zero: If True, omit hours when they are 0 in the timings.
            omit_voice_end: If True and this cue block has a WebVTT cue voice span as
                its only component, omit the voice end tag for brevity.

        Returns:
            Formatted cue block string.
        """
        parts = []
        if self.identifier:
            parts.append(f"{self.identifier}\n")
        timings_line = self.timings.format(omit_hours_if_zero=omit_hours_if_zero)
        parts.append(timings_line + "\n")
        for idx, span in enumerate(self.payload):
            if omit_voice_end and idx == 0 and len(self.payload) == 1 and span.component.kind == "v":
                parts.append(str(span).removesuffix("</v>"))
            else:
                parts.append(str(span))

        return "".join(parts) + "\n"

    def __str__(self) -> str:
        """Return a string representation of the WebVTT cue block.

        Always returns the full format including hours in timestamps (HH:MM:SS.mmm),
        even when hours are zero. Use `format(omit_hours_if_zero=True)` to get
        a shorter representation when hours are zero.
        Always returns the WebVTT cue voice spans with the voice end tag, even if this
        cue block has a WebVTT cue voice span as a single component in the payload. Use
        `format(omit_voice_end=True)` to get a shorter representation without the voice
        end tag.
        """
        return self.format()


class WebVTTFile(BaseModel):
    """A model representing a WebVTT file."""

    # pattern of a NOTE, STYLE or REGION block: it starts at the first line of the body or after an empty line
    _pattern: ClassVar[re.Pattern] = re.compile(
        r"(?:\A|(?<=\n\n))(STYLE|NOTE|REGION)\b[\s\S]*?(?:\n\n|\n(?=[^\n]*-->)|\Z)"
    )
    # consecutive non-empty lines without cue timings at the start of the text that follows "WEBVTT"
    _pattern_header: ClassVar[re.Pattern] = re.compile(r"\A(?:(?![^\n]*-->)[^\n]+(?:\n|\Z))*")
    cue_blocks: list[WebVTTCueBlock]
    title: str | None = None

    @staticmethod
    def verify_signature(content: str) -> bool:
        """Verify the WebVTT file signature.

        Conforms to the W3C WebVTT specification (https://www.w3.org/TR/webvtt1/),
        which allows a line terminator (CR, LF, or CRLF) immediately after "WEBVTT"
        in addition to a space or tab character.
        """
        if not content:
            return False
        elif len(content) == 6:
            return content == "WEBVTT"
        elif len(content) > 6 and content.startswith("WEBVTT"):
            return content[6] in (" ", "\t", "\r", "\n")
        else:
            return False

    @model_validator(mode="after")
    def validate_start_time(self) -> Self:
        """Validate cue start times.

        The start time offset of the cue must be greater than or equal to the start
        time offsets of all previous cues.
        """
        idx: int = 0
        while idx < (len(self.cue_blocks) - 1):
            if self.cue_blocks[idx + 1].timings.start < self.cue_blocks[idx].timings.start:
                raise ValueError(
                    f"The start time offset of block {idx + 1} must be greater than or"
                    " equal to the start time offsets of all previous cues in the file"
                )
            idx += 1

        return self

    @classmethod
    def parse(cls, raw: str) -> Self:
        """Parse a WebVTT file.

        Cues that are not in start time order are sorted by start time and a
        RuntimeWarning is emitted. Cues with the same start time keep their order in
        the file.

        Blocks end at an empty line. A line holding only whitespace is cue text. The lines
        after "WEBVTT", for example the "Kind: captions" and "Language: en" lines of YouTube
        captions, are a header that is ignored. It ends at the first empty line, or where a
        line with cue timings starts. NOTE, STYLE and REGION blocks are ignored too, and also
        end where a line with cue timings starts. The cue text is kept as written.

        Args:
            raw: The raw WebVTT file content.

        Returns:
            The parsed WebVTT file.
        """
        # Normalize newlines to LF
        raw = raw.replace("\r\n", "\n").replace("\r", "\n")

        # Check WebVTT signature
        if not cls.verify_signature(raw):
            raise ValueError("Invalid WebVTT file signature")

        # Strip "WEBVTT" header line
        lines = raw.split("\n", 1)
        title = lines[0].removeprefix("WEBVTT").strip() or None
        body = lines[1] if len(lines) > 1 else ""

        # Skip the header lines and the empty lines that follow them
        body = cls._pattern_header.sub("", body).lstrip("\n")

        # Remove NOTE/STYLE/REGION blocks
        body = re.sub(cls._pattern, "", body)

        # Split into cue blocks
        raw_blocks = cls._split_blocks(body.strip("\n"))
        cues: list[WebVTTCueBlock] = []
        for block in raw_blocks:
            if not block.strip():
                continue
            try:
                cues.append(WebVTTCueBlock.parse(block))
            except ValueError as e:
                warnings.warn(f"Failed to parse cue block:\n{block}\n{e}", RuntimeWarning)

        if any(cur.timings.start < prev.timings.start for prev, cur in pairwise(cues)):
            warnings.warn("The cues are not in start time order, sorting them by start time", RuntimeWarning)
            cues.sort(key=lambda cue: cue.timings.start)

        return cls(title=title, cue_blocks=cues)

    @staticmethod
    def _starts_cue(lines: list[str], index: int) -> bool:
        """Check whether a cue starts at the given line.

        Args:
            lines: The lines of the file body.
            index: The index of the line to check.

        Returns:
            True if the line holds the cue timings, or if it is a non-empty identifier line
            followed by a line with the cue timings.
        """
        if index >= len(lines):
            return False
        return "-->" in lines[index] or (bool(lines[index]) and index + 1 < len(lines) and "-->" in lines[index + 1])

    @classmethod
    def _split_blocks(cls, body: str) -> list[str]:
        """Split the file body into blocks at empty lines.

        A line holding only whitespace is cue text, like the " " line that starts every
        cue of a YouTube caption file, and it stays in the cue that contains it. It still
        ends that cue when the next cue starts right after it: its timings are on the next
        line, or on the one after a non-empty identifier line.

        Args:
            body: The raw body of the WebVTT file.

        Returns:
            A list of block strings split at empty lines.
        """
        lines = body.split("\n")
        blocks: list[list[str]] = [[]]
        for index, line in enumerate(lines):
            if not line:
                blocks.append([])
                continue
            blocks[-1].append(line)
            if not line.strip() and cls._starts_cue(lines, index + 1):
                blocks.append([])
        return ["\n".join(block) for block in blocks if block]

    def __iter__(self) -> Iterator[WebVTTCueBlock]:  # type: ignore[override]
        """Return an iterator over the cue blocks."""
        return iter(self.cue_blocks)

    def __getitem__(self, idx) -> WebVTTCueBlock:
        """Return the cue block at the given index."""
        return self.cue_blocks[idx]

    def __len__(self) -> int:
        """Return the number of cue blocks."""
        return len(self.cue_blocks)

    def format(self, omit_hours_if_zero: bool = False, omit_voice_end: bool = False) -> str:
        """Format the WebVTT file as a string.

        Args:
            omit_hours_if_zero: If True, omit hours when they are 0 in the timings.
            omit_voice_end: If True and cue blocks have a WebVTT cue voice span as
                the only component, omit the voice end tag for brevity.

        Returns:
            Formatted WebVTT file string.
        """
        parts: list[str] = []

        if self.title:
            parts.append(f"WEBVTT {self.title}\n")
        else:
            parts.append("WEBVTT\n")

        for cue_block in self.cue_blocks:
            parts.append("\n")
            parts.append(cue_block.format(omit_hours_if_zero=omit_hours_if_zero, omit_voice_end=omit_voice_end))

        # Remove the trailing newline from the last cue block
        return "".join(parts).rstrip("\n")

    def __str__(self) -> str:
        """Return a string representation of the WebVTT file.

        Always returns the full format including hours in timestamps (HH:MM:SS.mmm),
        even when hours are zero. Use `format(omit_hours_if_zero=True)` to get
        a shorter representation when hours are zero.
        """
        return self.format()
