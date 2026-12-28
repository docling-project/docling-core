"""Document-origin model."""

import mimetypes
import typing
from typing import Optional

from pydantic import AnyUrl, BaseModel, field_validator

from docling_core.types.doc.common.scalars import Uint64


class DocumentOrigin(BaseModel):
    """FileSource."""

    mimetype: str  # the mimetype of the original file
    binary_hash: Uint64  # the binary hash of the original file.
    # TODO: Change to be Uint64 and provide utility method to generate

    filename: str  # The name of the original file, including extension, without path.
    # Could stem from filesystem, source URI, Content-Disposition header, ...

    uri: AnyUrl | None = (
        None  # any possible reference to a source file,
        # from any file handler protocol (e.g. https://, file://, s3://)
    )

    _extra_mimetypes: typing.ClassVar[list[str]] = [
        "application/calendar+json",
        "application/calendar+xml",
        "application/epub+zip",
        "application/rtf",
        "application/vnd.apple.pages",
        "application/vnd.apple.numbers",
        "application/vnd.apple.keynote",
        "application/vnd.box.boxnote",
        "application/vnd.cv+pdf",
        "application/vnd.docling.ebcdic",
        "application/vnd.ibm.modcap",
        "application/vnd.oasis.opendocument.presentation",
        "application/vnd.oasis.opendocument.spreadsheet",
        "application/vnd.oasis.opendocument.text",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/vnd.openxmlformats-officedocument.presentationml.slideshow",
        "application/vnd.openxmlformats-officedocument.presentationml.template",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.template",
        "application/x-afp",
        "application/x-ebcdic",
        "application/x-iwork-pages-sffpages",
        "application/x-iwork-numbers-sffnumbers",
        "application/x-iwork-keynote-sffkey",
        "application/x-mimearchive",
        "application/zip",
        "audio/flac",
        "audio/m4a",
        "audio/mp4",
        "audio/mp3",
        "audio/ogg",
        "audio/wav",
        "audio/x-wav",
        "multipart/related",
        "text/asciidoc",
        "text/calendar",
        "text/csv",
        "text/markdown",
        "text/vtt",
        "text/x-vcalendar",
        "video/matroska",
        "video/x-matroska",
    ]

    @field_validator("binary_hash", mode="before")
    @classmethod
    def parse_hex_string(cls, value):
        """parse_hex_string."""
        if isinstance(value, str):
            try:
                # Convert hex string to an integer
                hash_int = Uint64(value, 16)
                # Mask to fit within 64 bits (unsigned)
                return hash_int & 0xFFFFFFFFFFFFFFFF  # TODO be sure it doesn't clip uint64 max
            except ValueError:
                raise ValueError(f"Invalid sha256 hexdigest: {value}")
        return value  # If already an int, return it as is.

    @field_validator("mimetype")
    @classmethod
    def validate_mimetype(cls, v):
        """validate_mimetype."""
        # Check if the provided MIME type is valid using mimetypes module
        supported = (*mimetypes.types_map.values(), *cls._extra_mimetypes)
        if v not in supported and not (
            v.isascii() and any(mime.isascii() and v.lower() == mime.lower() for mime in supported)
        ):
            raise ValueError(f"'{v}' is not a valid MIME type")
        return v
