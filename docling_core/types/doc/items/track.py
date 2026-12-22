"""Track item: a sequence of cues, e.g. a media transcript or a conversation."""

import typing

from pydantic import field_validator

from docling_core.types.doc.common.reference import MediaRef
from docling_core.types.doc.items.node import FloatingItem
from docling_core.types.doc.labels import DocItemLabel


class TrackItem(FloatingItem):
    """A sequence of cues, each optionally attributed to a voice and aligned with a timeline.

    For example, a media transcript (subtitles, captions or the diarized speech of an audio
    or video recording) or a conversation. A track maps to the DocLang ``<track>`` element.

    Its children are the cues: items whose ``source`` is a ``TrackSource`` with a start
    and an end time, or neither for a cue without timing, and an optional voice (e.g. a
    speaker, or a role in a conversation). A cue is the ``TextItem`` of a turn, the
    ``PictureItem`` of a frame (e.g. a sampled video frame or a slide), or any other
    content of a turn, such as a formula or code; the members of a group (e.g. a list)
    each carry the source. A formatted turn is a ``TextItem`` with empty text and an
    ``InlineGroup`` child.

    The ``image`` is the cover, one picture for the whole track (e.g. podcast artwork or
    the poster frame of a video). Like other floating items, a track can carry a location
    (``prov``) and captions.

    The ``audio`` or ``video`` is the recording the times refer to, measured from its
    start. A video covers its own sound; both are set only for separate files.
    """

    label: typing.Literal[DocItemLabel.TRACK] = DocItemLabel.TRACK
    audio: MediaRef | None = None
    video: MediaRef | None = None

    @field_validator("audio")
    @classmethod
    def _check_audio(cls, v: MediaRef | None) -> MediaRef | None:
        if v is not None and not v.mimetype.startswith("audio/"):
            raise ValueError(f"Not an audio media type: {v.mimetype!r}")
        return v

    @field_validator("video")
    @classmethod
    def _check_video(cls, v: MediaRef | None) -> MediaRef | None:
        if v is not None and not v.mimetype.startswith("video/"):
            raise ValueError(f"Not a video media type: {v.mimetype!r}")
        return v
