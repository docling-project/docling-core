"""Source models describing where extracted media cues originate."""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self


class BaseSource(BaseModel):
    """Base class for source information.

    Represents the source of an extracted component within a digital asset.
    """

    kind: Annotated[str, Field(description="Kind of source. It is used as a discriminator for the source type.")]


class TrackSource(BaseSource):
    """Source metadata for a cue extracted from a media track or a conversation.

    A `TrackSource` instance identifies a cue in a media track (audio, video, subtitles, screen-recording captions,
    etc.) or in a conversation. A *cue* here refers to any discrete segment that was pulled out of the original
    asset, e.g., a subtitle block, an audio clip, a timed marker in a screen-recording, or a turn of a conversation.

    A cue has both a start and an end time, or neither: a cue without timing (``start_time is None``), e.g. of a
    conversation or of a transcript whose timing is unknown, has no position on the timeline.
    """

    model_config = ConfigDict(regex_engine="python-re")
    kind: Annotated[Literal["track"], Field(description="Identifies this type of source.")] = "track"
    start_time: Annotated[
        float | None,
        Field(
            examples=[11.0, 6.5, 5370.0],
            description="Start time offset of the track cue in seconds, or None for a cue without timing",
        ),
    ] = None
    end_time: Annotated[
        float | None,
        Field(
            examples=[12.0, 8.2, 5370.1],
            description=(
                "End time offset of the track cue in seconds, equal to the start time for an instant, "
                "or None for a cue without timing"
            ),
        ),
    ] = None
    identifier: Annotated[
        str | None, Field(description="An identifier of the cue", examples=["test", "123", "b72d946"])
    ] = None
    voice: Annotated[
        str | None,
        Field(
            description="The name of the voice in this track (the speaker or role)",
            examples=["John", "Mary", "Speaker 1", "user"],
        ),
    ] = None

    @model_validator(mode="after")
    def check_times(self) -> Self:
        """Ensure a cue has both times or neither, and does not end before it starts: equal times are an instant."""
        if (self.start_time is None) != (self.end_time is None):
            raise ValueError("A track cue must have both a start and an end time, or neither")
        if self.start_time is not None and self.end_time is not None and self.end_time < self.start_time:
            raise ValueError("End time must not be earlier than start time")
        return self


SourceType = Annotated[TrackSource, Field(discriminator="kind")]
"""Union type for all source types.

This type alias represents a discriminated union of all available source types that can be associated with
extracted elements in a document. The `kind` field is used as a discriminator to determine the specific
source type at runtime.

Currently supported source types:
    - `TrackSource`: For elements extracted from media assets (audio, video, subtitles) or conversations

Notes:
    - Additional source types may be added to this union in the future to support other content sources.
    - For documents with an implicit or explicit layout, such as PDF, HTML, docx, pptx, or markdown files, the
        `ProvenanceItem` should still be used.
"""
