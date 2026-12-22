"""Reference, image-reference and provenance models."""

import base64
import mimetypes
from bisect import bisect_left, bisect_right
from enum import Enum
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Optional, Union
from urllib.parse import unquote

import numpy as np
from PIL import Image as PILImage
from pydantic import AnyUrl, BaseModel, ConfigDict, Field, field_validator
from typing_extensions import Self

from docling_core.types.base import _JSON_POINTER_REGEX
from docling_core.types.doc.base import BoundingBox, Orientation, Size
from docling_core.types.doc.common.scalars import CharSpan
from docling_core.types.doc.utils import _ensure_within_size_limit, _normalize_image_for_png
from docling_core.utils.settings import settings

try:
    import cv2

    CV2_INSTALLED = True
except ImportError:
    CV2_INSTALLED = False

if TYPE_CHECKING:
    from docling_core.types.doc.document import DoclingDocument


def _shift_index(item_index: int, deleted: list[int]) -> int:
    """Return the index an item moves to when the items at the sorted `deleted` indices are removed."""
    return item_index - bisect_right(deleted, item_index)


def _is_deleted(item_index: int, deleted: list[int]) -> bool:
    """Tell whether `item_index` is in the sorted list `deleted`."""
    pos = bisect_left(deleted, item_index)
    return pos < len(deleted) and deleted[pos] == item_index


class RefItem(BaseModel):
    """RefItem."""

    cref: str = Field(alias="$ref", pattern=_JSON_POINTER_REGEX)

    # This method makes RefItem compatible with DocItem
    def get_ref(self):
        """get_ref."""
        return self

    model_config = ConfigDict(
        populate_by_name=True,
    )

    def _split_ref_to_path(self):
        """Get the path of the reference."""
        return self.cref.split("/")

    def resolve(self, doc: "DoclingDocument"):
        """Resolve the path in the document."""
        path_components = self.cref.split("/")
        if (num_comps := len(path_components)) == 3:
            _, path, index_str = path_components
            index = int(index_str)
            obj = doc.__getattribute__(path)[index]
        elif num_comps == 2:
            _, path = path_components
            obj = doc.__getattribute__(path)
        else:
            raise RuntimeError(f"Unsupported number of path components: {num_comps}")
        return obj

    def _update_with_lookup(
        self,
        lookup: dict[str, list[int]],
    ) -> None:
        path = self._split_ref_to_path()
        if len(path) == 3 and (item_label := path[1]) in lookup:
            new_index = _shift_index(int(path[2]), lookup[item_label])
            self.cref = f"#/{item_label}/{new_index}"


class FineRef(RefItem):
    """Fine-granular reference item that can capture span range info."""

    range: tuple[int, int] | None = None  # start_inclusive, end_exclusive


# Media types allowed for track media, with the archive file extension of each.
# They match the content types a DocLang archive declares for ``audio/`` and ``video/``.
MEDIA_EXTENSIONS: dict[str, str] = {
    "audio/mpeg": "mp3",
    "audio/mp4": "m4a",
    "audio/aac": "aac",
    "audio/ogg": "ogg",
    "audio/wav": "wav",
    "audio/flac": "flac",
    "audio/x-ms-wma": "wma",
    "audio/x-aiff": "aiff",
    "video/mp4": "mp4",
    "video/webm": "webm",
    "video/x-matroska": "mkv",
    "video/quicktime": "mov",
    "video/x-m4v": "m4v",
    "video/x-ms-wmv": "wmv",
    "video/x-ms-asf": "asf",
    "video/x-msvideo": "avi",
    "video/mpeg": "mpg",
    "video/x-flv": "flv",
}
_MEDIA_TYPES_BY_EXTENSION = {ext: mimetype for mimetype, ext in MEDIA_EXTENSIONS.items()} | {
    "opus": "audio/ogg",
    "aif": "audio/x-aiff",
    "mpeg": "video/mpeg",
}


def media_type_of(name: str) -> str | None:
    """Return the allowed media type for a file name's extension, if any."""
    return _MEDIA_TYPES_BY_EXTENSION.get(Path(name).suffix.lower().lstrip("."))


class MediaRef(BaseModel):
    """A reference to an audio or video recording.

    The ``uri`` is document content: a local path is read only for a ``MediaRef`` made
    with ``from_file``, or after an explicit opt-in (``settings.allow_media_file_uri``).
    Remote URIs are never fetched, and the media is never decoded. A ``MediaRef`` made
    with ``from_bytes`` holds its media in memory instead.
    """

    mimetype: str
    uri: AnyUrl | Path = Field(union_mode="left_to_right")
    # The media itself, as a file or as bytes
    _content: Path | bytes | None = None

    @field_validator("mimetype")
    @classmethod
    def _check_mimetype(cls, v: str) -> str:
        if v not in MEDIA_EXTENSIONS:
            raise ValueError(f"Unsupported media type: {v!r}")
        return v

    @field_validator("uri")
    @classmethod
    def _check_uri(cls, v: AnyUrl | Path) -> AnyUrl | Path:
        if isinstance(v, AnyUrl) and v.scheme == "data":
            raise ValueError("data: URIs are not supported for media")
        return v

    @classmethod
    def from_file(cls, path: str | Path, mimetype: str | None = None) -> Self:
        """Reference a local file, which saving may read without a further opt-in."""
        path = Path(path).resolve()
        if not path.is_file():
            raise ValueError(f"Media file not found or not a regular file: {path}")
        if mimetype is None:
            mimetype = media_type_of(path.name)
            if mimetype is None:
                raise ValueError(f"Cannot tell the media type of {path.name!r}")
        ref = cls(mimetype=mimetype, uri=path)
        ref._content = path
        return ref

    @classmethod
    def from_bytes(cls, data: bytes, mimetype: str, uri: AnyUrl | Path | str) -> Self:
        """Hold media in memory, e.g. a recording embedded in another file.

        ``uri`` tells where the media comes from, such as its path inside a package. It is
        kept as document content, and never read. The bytes are not part of the document's
        JSON, but saving as a DocLang archive stores them.
        """
        if not isinstance(data, bytes):
            raise TypeError(f"data must be bytes, not {type(data).__name__}")
        ref = cls(mimetype=mimetype, uri=uri)
        ref._content = data
        return ref

    @property
    def extension(self) -> str:
        """The file extension for the media type, e.g. ``mp3``."""
        return MEDIA_EXTENSIONS[self.mimetype]

    def _readable_content(self, allow_local: bool = False) -> Path | bytes | None:
        """Return the media as a file to read or as bytes, or None if there is none or it may not be read."""
        if self._content is not None:
            return self._content
        if isinstance(self.uri, Path):
            path = self.uri
        elif isinstance(self.uri, AnyUrl) and self.uri.scheme == "file":
            path = Path(unquote(str(self.uri.path)))
        else:
            return None
        if not (allow_local or settings.allow_media_file_uri):
            return None
        return path if path.is_file() else None


class ImageRef(BaseModel):
    """ImageRef."""

    mimetype: str
    dpi: int
    size: Size
    uri: AnyUrl | Path = Field(union_mode="left_to_right")
    _pil: PILImage.Image | None = None

    def _local_path(self) -> Path | None:
        """Return the local filesystem path of a file:// or plain path URI, else None."""
        if isinstance(self.uri, Path):
            return self.uri
        if isinstance(self.uri, AnyUrl) and self.uri.scheme == "file":
            return Path(unquote(str(self.uri.path)))
        return None

    def _load_local_image(self, base_dir: Path | None = None) -> None:
        """Read a local image into memory, without the settings check.

        Only for explicit opt-ins, see ``DoclingDocument.load_local_images``.
        """
        if self._pil is not None or (local_path := self._local_path()) is None:
            return
        if base_dir is not None:
            local_path = base_dir / local_path
        if not local_path.is_file():
            raise ValueError(f"Image file not found or not a regular file: {local_path}")
        _ensure_within_size_limit(
            local_path,
            max_size=settings.max_image_decoded_size,
            label="Image file",
        )
        with PILImage.open(local_path) as pil:
            self._pil = pil.copy()

    @property
    def pil_image(self) -> PILImage.Image | None:
        """Return the PIL Image."""
        if self._pil is not None:
            return self._pil

        if (local_path := self._local_path()) is not None:
            if not settings.allow_image_file_uri:
                raise ValueError(
                    "Reading local image files (file:// URIs and filesystem paths) is not enabled; "
                    "set DOCLINGCORE_ALLOW_IMAGE_FILE_URI=true, or call DoclingDocument.load_local_images() "
                    "for trusted documents."
                )
            _ensure_within_size_limit(
                local_path,
                max_size=settings.max_image_decoded_size,
                label="Image file",
            )
            self._pil = PILImage.open(local_path)
        elif isinstance(self.uri, AnyUrl) and self.uri.scheme == "data":
            encoded_img = str(self.uri).split(",")[1]
            decoded_img = base64.b64decode(encoded_img)

            if len(decoded_img) > settings.max_image_decoded_size:
                raise ValueError(f"Decoded image exceeds size limit of {settings.max_image_decoded_size} bytes.")

            self._pil = PILImage.open(BytesIO(decoded_img))
        # else: HTTP(S) and other remote schemes are intentionally not fetched.
        # If remote fetch is enabled, it must use host allowlists and block
        # private, link-local, and cloud-metadata addresses (SSRF controls).

        return self._pil

    @field_validator("mimetype")
    @classmethod
    def validate_mimetype(cls, v):
        """validate_mimetype."""
        # Check if the provided MIME type is valid using mimetypes module
        if v not in mimetypes.types_map.values():
            raise ValueError(f"'{v}' is not a valid MIME type")
        return v

    @staticmethod
    def _to_img_str_cv2(image: PILImage.Image) -> str:
        arr = np.ascontiguousarray(np.asarray(image))

        if image.mode == "RGB":
            encoded = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        elif image.mode == "RGBA":
            encoded = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
        elif image.mode == "L":
            encoded = arr
        else:
            return ImageRef._to_img_str_pil(image)

        # OpenCV defaults to compression level 1; 6 matches PIL and keeps files comparable.
        ok, buffered = cv2.imencode(".png", encoded, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        if not ok:
            return ImageRef._to_img_str_pil(image)

        return base64.b64encode(buffered.tobytes()).decode("utf-8")

    @staticmethod
    def _to_img_str_pil(image: PILImage.Image) -> str:
        buffered = BytesIO()
        _normalize_image_for_png(image).save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return img_str

    @classmethod
    def from_pil(cls, image: PILImage.Image, dpi: int) -> Self:
        """Construct ImageRef from a PIL Image."""
        if CV2_INSTALLED:
            img_str = cls._to_img_str_cv2(image)
        else:
            img_str = cls._to_img_str_pil(image)
        img_uri = f"data:image/png;base64,{img_str}"
        return cls(
            mimetype="image/png",
            dpi=dpi,
            size=Size(width=image.width, height=image.height),
            uri=img_uri,
            _pil=image,
        )


class ProvenanceItem(BaseModel):
    """Provenance information for elements extracted from a textual document.

    A `ProvenanceItem` object acts as a lightweight pointer back into the original
    document for an extracted element. It applies to documents with an explicit
    or implicit layout, such as PDF, HTML, docx, or pptx.
    """

    page_no: Annotated[int, Field(description="Page number")]
    bbox: Annotated[BoundingBox, Field(description="Bounding box")]
    charspan: CharSpan


class OcrOrientationOutcome(str, Enum):
    """Why an OCR engine applied the orientation it did to a region."""

    # No second reading was taken: detection reported upright, or failed. This
    # does not confirm the region is upright: a turn that detection missed is
    # also recorded as read_once.
    READ_ONCE = "read_once"
    TURNED_WON = "turned_won"  # read both ways; the turned reading scored higher
    UPRIGHT_WON = "upright_won"  # read both ways; the upright reading scored higher
    TIE = "tie"  # read both ways; equal scores, so the region was kept as it is


class OcrOrientationScore(BaseModel):
    """How well an OCR engine read a region at one orientation."""

    angle: Annotated[Orientation, Field(description="Orientation the region was read at")]
    score: Annotated[float, Field(description="Reading score; higher is better, comparable within one region only")]


class OcrOrientationDecision(BaseModel):
    """The orientation an OCR engine chose for one region of a page.

    An engine may report that a region is turned and read it both ways before
    choosing; this records what it reported, how each reading scored, and what
    it applied, so that a wrong choice can be found without converting again.
    """

    engine: Annotated[str, Field(description="OCR engine that made the decision, e.g. 'tesserocr'")]
    engine_version: Annotated[
        str | None,
        Field(description="Version of the OCR engine, e.g. the Tesseract version; None if unknown"),
    ] = None
    region: Annotated[BoundingBox, Field(description="OCR region in page coordinates")]
    reported_angle: Annotated[
        Orientation | None,
        Field(description="Orientation the engine's detection reported; None if detection failed"),
    ]
    reported_confidence: Annotated[
        float | None,
        Field(description="Confidence the engine gave for reported_angle, on its own scale; None if not given"),
    ]
    scores: Annotated[
        list[OcrOrientationScore],
        Field(description="Score of each orientation read; empty if the region was read once"),
    ] = []
    applied_angle: Annotated[Orientation, Field(description="Orientation the region was read at for the output")]
    outcome: Annotated[
        OcrOrientationOutcome,
        Field(
            description=(
                "Why applied_angle was chosen. read_once means no second reading was taken; "
                "it does not confirm the region is upright"
            )
        ),
    ]


class PageItem(BaseModel):
    """PageItem."""

    # A page carries separate root items for furniture and body,
    # only referencing items on the page
    size: Size
    image: ImageRef | None = None
    page_no: int
    ocr_orientation: Annotated[
        list[OcrOrientationDecision] | None,
        Field(description="Orientation decision of each OCR region of the page, if recorded"),
    ] = None
