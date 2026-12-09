"""Datastructures for PaginatedDocument."""

import copy
import json
import logging
import math
import re
import typing
import warnings
from collections.abc import Iterable, Iterator, Sequence
from enum import Enum
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Literal,
    NamedTuple,
    Optional,
    Union,
)

import numpy as np
from PIL import Image as PILImage
from PIL import ImageColor, ImageDraw, ImageFont
from PIL.ImageFont import FreeTypeFont
from pydantic import (
    AnyUrl,
    BaseModel,
    Field,
    FieldSerializationInfo,
    InstanceOf,
    PlainSerializer,
    SerializerFunctionWrapHandler,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import PydanticSerializationUnexpectedValue

from docling_core.types.doc.base import (
    BoundingBox,
    CoordOrigin,
    ImageRefMode,
    PydanticSerCtxKey,
    Size,
    round_pydantic_float,
)
from docling_core.types.doc.document import ImageRef

_logger = logging.getLogger(__name__)

PageNumber = typing.Annotated[int, Field(ge=1)]


class TextCellUnit(str, Enum):
    """Enumeration of text cell units for segmented PDF page processing."""

    CHAR = "char"
    WORD = "word"
    LINE = "line"

    def __str__(self) -> str:
        """Return string representation of the enum value."""
        return str(self.value)


class PdfPageBoundaryType(str, Enum):
    """Enumeration of PDF page boundary types."""

    ART_BOX = "art_box"
    BLEED_BOX = "bleed_box"
    CROP_BOX = "crop_box"
    MEDIA_BOX = "media_box"
    TRIM_BOX = "trim_box"

    def __str__(self) -> str:
        """Return string representation of the enum value."""
        return str(self.value)


ColorChannelValue = Annotated[int, Field(ge=0, le=255)]


class ColorRGBA(BaseModel):
    """Model representing an RGBA color value."""

    r: ColorChannelValue
    g: ColorChannelValue
    b: ColorChannelValue
    a: ColorChannelValue = 255

    def as_tuple(self) -> tuple[int, int, int, int]:
        """Return the color components as a tuple."""
        return (self.r, self.g, self.b, self.a)

    def __iter__(self):
        """Yield the color components for iteration."""
        yield from (self.r, self.g, self.b, self.a)


class Coord2D(NamedTuple):
    """A 2D coordinate with x and y components."""

    x: float
    y: float


class BoundingRectangle(BaseModel):
    """Model representing a rectangular boundary with four corner points."""

    r_x0: float
    r_y0: float

    r_x1: float
    r_y1: float

    r_x2: float
    r_y2: float

    r_x3: float
    r_y3: float

    coord_origin: CoordOrigin = CoordOrigin.BOTTOMLEFT

    @field_serializer("r_x0", "r_y0", "r_x1", "r_y1", "r_x2", "r_y2", "r_x3", "r_y3")
    def _serialize(self, value: float, info: FieldSerializationInfo) -> float:
        return round_pydantic_float(value, info.context, PydanticSerCtxKey.COORD_PREC)

    @property
    def width(self) -> float:
        """Calculate the width of the rectangle."""
        return np.sqrt((self.r_x1 - self.r_x0) ** 2 + (self.r_y1 - self.r_y0) ** 2)

    @property
    def height(self) -> float:
        """Calculate the height of the rectangle."""
        return np.sqrt((self.r_x3 - self.r_x0) ** 2 + (self.r_y3 - self.r_y0) ** 2)

    @property
    def angle(self) -> float:
        """Calculate the angle of the rectangle in radians (0-2pi range)."""
        p_0 = ((self.r_x0 + self.r_x3) / 2.0, (self.r_y0 + self.r_y3) / 2.0)
        p_1 = ((self.r_x1 + self.r_x2) / 2.0, (self.r_y1 + self.r_y2) / 2.0)

        delta_x, delta_y = p_1[0] - p_0[0], p_1[1] - p_0[1]
        if self.coord_origin == CoordOrigin.TOPLEFT:
            delta_y = -delta_y

        if abs(delta_y) < 1.0e-3:
            angle = 0.0
        elif abs(delta_x) < 1.0e-3:
            angle = np.pi / 2.0 if delta_y > 0 else -np.pi / 2.0
        else:
            angle = math.atan(delta_y / delta_x)
        if delta_x < 0:
            angle += np.pi
        angle = angle % (2 * np.pi)
        return angle

    @property
    def angle_360(self) -> int:
        """Calculate the angle of the rectangle in degrees (0-360 range)."""
        return round(self.angle / np.pi * 180)

    @property
    def centre(self):
        """Calculate the center point of the rectangle."""
        return (self.r_x0 + self.r_x1 + self.r_x2 + self.r_x3) / 4.0, (
            self.r_y0 + self.r_y1 + self.r_y2 + self.r_y3
        ) / 4.0

    def to_bounding_box(self) -> BoundingBox:
        """Convert to a BoundingBox representation."""
        if self.coord_origin == CoordOrigin.BOTTOMLEFT:
            top = max([self.r_y0, self.r_y1, self.r_y2, self.r_y3])
            bottom = min([self.r_y0, self.r_y1, self.r_y2, self.r_y3])
        else:
            top = min([self.r_y0, self.r_y1, self.r_y2, self.r_y3])
            bottom = max([self.r_y0, self.r_y1, self.r_y2, self.r_y3])

        left = min([self.r_x0, self.r_x1, self.r_x2, self.r_x3])
        right = max([self.r_x0, self.r_x1, self.r_x2, self.r_x3])

        return BoundingBox(
            l=left,
            b=bottom,
            r=right,
            t=top,
            coord_origin=self.coord_origin,
        )

    @classmethod
    def from_bounding_box(cls, bbox: BoundingBox) -> "BoundingRectangle":
        """Convert a BoundingBox into a BoundingRectangle."""
        return cls(
            r_x0=bbox.l,
            r_y0=bbox.b,
            r_x2=bbox.r,
            r_y2=bbox.t,
            r_x1=bbox.r,
            r_y1=bbox.b,
            r_x3=bbox.l,
            r_y3=bbox.t,
            coord_origin=bbox.coord_origin,
        )

    def to_polygon(self) -> list[Coord2D]:
        """Convert to a list of point coordinates forming a polygon."""
        return [
            Coord2D(self.r_x0, self.r_y0),
            Coord2D(self.r_x1, self.r_y1),
            Coord2D(self.r_x2, self.r_y2),
            Coord2D(self.r_x3, self.r_y3),
        ]

    def to_bottom_left_origin(self, page_height: float) -> "BoundingRectangle":
        """Convert coordinates to use bottom-left origin.

        Args:
            page_height: The height of the page

        Returns:
            BoundingRectangle with bottom-left origin
        """
        if self.coord_origin == CoordOrigin.BOTTOMLEFT:
            return self
        elif self.coord_origin == CoordOrigin.TOPLEFT:
            return BoundingRectangle(
                r_x0=self.r_x0,
                r_x1=self.r_x1,
                r_x2=self.r_x2,
                r_x3=self.r_x3,
                r_y0=page_height - self.r_y0,
                r_y1=page_height - self.r_y1,
                r_y2=page_height - self.r_y2,
                r_y3=page_height - self.r_y3,
                coord_origin=CoordOrigin.BOTTOMLEFT,
            )

    def to_top_left_origin(self, page_height: float) -> "BoundingRectangle":
        """Convert coordinates to use top-left origin.

        Args:
            page_height: The height of the page

        Returns:
            BoundingRectangle with top-left origin
        """
        if self.coord_origin == CoordOrigin.TOPLEFT:
            return self
        elif self.coord_origin == CoordOrigin.BOTTOMLEFT:
            return BoundingRectangle(
                r_x0=self.r_x0,
                r_x1=self.r_x1,
                r_x2=self.r_x2,
                r_x3=self.r_x3,
                r_y0=page_height - self.r_y0,
                r_y1=page_height - self.r_y1,
                r_y2=page_height - self.r_y2,
                r_y3=page_height - self.r_y3,
                coord_origin=CoordOrigin.TOPLEFT,
            )


class OrderedElement(BaseModel):
    """Base model for elements that have an ordering index."""

    index: int = -1


class ColorMixin(BaseModel):
    """Mixin class that adds color attributes to a model."""

    rgba: ColorRGBA = ColorRGBA(r=0, g=0, b=0, a=255)


class TextDirection(str, Enum):
    """Enumeration for text direction options."""

    LEFT_TO_RIGHT = "left_to_right"
    RIGHT_TO_LEFT = "right_to_left"
    UNSPECIFIED = "unspecified"


class TextCell(ColorMixin, OrderedElement):
    """Model representing a text cell with positioning and content information."""

    rect: Annotated[
        BoundingRectangle,
        Field(description="Oriented rectangle enclosing the cell on the page."),
    ]

    text: Annotated[str, Field(description="Text content of the cell.")]
    orig: Annotated[
        str,
        Field(
            description=(
                "Original, untreated text of the cell as produced by the "
                "extraction backend, before any downstream normalization "
                "applied to `text`."
            )
        ),
    ]

    text_direction: Annotated[
        TextDirection,
        Field(description="Reading direction of the text within the cell."),
    ] = TextDirection.LEFT_TO_RIGHT

    confidence: Annotated[
        float,
        Field(
            description=(
                "Confidence of the text extraction. Cells read directly from "
                "digital text keep the default of 1.0; OCR backends set the "
                "recognition score reported by the OCR engine."
            )
        ),
    ] = 1.0
    from_ocr: Annotated[
        bool,
        Field(
            description=(
                "Whether the cell was produced by OCR rather than extracted from the document's digital text layer."
            )
        ),
    ]

    @field_serializer("confidence")
    def _serialize(self, value: float, info: FieldSerializationInfo) -> float:
        return round_pydantic_float(value, info.context, PydanticSerCtxKey.CONFID_PREC)

    def to_bounding_box(self) -> BoundingBox:
        """Convert the cell rectangle to a BoundingBox."""
        return self.rect.to_bounding_box()

    def to_bottom_left_origin(self, page_height: float):
        """Convert the cell's coordinates to use bottom-left origin.

        Args:
            page_height: The height of the page
        """
        self.rect = self.rect.to_bottom_left_origin(page_height=page_height)

    def to_top_left_origin(self, page_height: float):
        """Convert the cell's coordinates to use top-left origin.

        Args:
            page_height: The height of the page
        """
        self.rect = self.rect.to_top_left_origin(page_height=page_height)


class TextCellSequence(Sequence[TextCell]):
    """Read-only sequence of text cells that a backend may build on demand.

    The cell fields of a `SegmentedPage` accept it as is, without validating each cell, and serialize it as a
    list. `len()` must not build cells: the page validator calls it to set `has_chars`, `has_words` and `has_lines`.
    """

    def indices_in_bbox(self, bbox: BoundingBox, page_height: float) -> Iterable[int]:
        """Return the ascending indices of the cells that may overlap `bbox` with a positive area.

        `bbox` may use either coordinate origin. A superset is fine: `SegmentedPdfPage.get_cells_in_bbox` applies
        its exact test to these cells only. The default returns all indices.
        """
        return range(len(self))

    def __eq__(self, other: object) -> bool:
        """Compare item by item with any sequence, so a page holding it equals the same page built from a list."""
        if not isinstance(other, Sequence):
            return NotImplemented
        return list(self) == list(other)


def _serialize_by_list_branch(value):
    raise PydanticSerializationUnexpectedValue("cells serialize by the list branch")


# A cell field takes a TextCellSequence as is, else a list validated per item as before. left_to_right ensures that
# the list branch, which would build and validate every cell, never runs on a sequence. The sequence branch refuses
# to serialize, so the union serializes every value (a sequence as a list) by the declared list type, as before.
_CellSeq = SkipJsonSchema[Annotated[InstanceOf[TextCellSequence], PlainSerializer(_serialize_by_list_branch)]]


class PdfCellRenderingMode(int, Enum):
    """Text Rendering Mode, according to PDF32000."""

    FILL_TEXT = 0
    STROKE_TEXT = 1
    FILL_THEN_STROKE = 2
    INVISIBLE = 3
    FILL_AND_CLIPPING = 4
    STROKE_AND_CLIPPING = 5
    FILL_THEN_STROKE_AND_CLIPPING = 6
    ONLY_CLIPPING = 7
    UNKNOWN = -1


class PdfTextCell(TextCell):
    """Specialized text cell for PDF documents with font information."""

    rendering_mode: PdfCellRenderingMode  # Turn into enum (PDF32000 Text Rendering Mode)
    widget: bool  # Determines if this belongs to fillable PDF field.

    font_key: str
    font_name: str

    from_ocr: Literal[False] = False

    @model_validator(mode="before")
    @classmethod
    def update_ltr_property(cls, data: dict) -> dict:
        """Update text direction property from left_to_right flag."""
        if "left_to_right" in data:
            data["text_direction"] = "left_to_right" if data["left_to_right"] else "right_to_left"
        # if "ordering" in data:
        #    data["index"] = data["ordering"]
        return data


class PdfWidget(OrderedElement):
    """One PDF widget annotation with raw AcroForm field state.

    ``widget_field_flags`` is the inherited ``/Ff`` mask and
    ``widget_appearance_state`` is the local ``/AS`` name, including its slash.
    """

    rect: BoundingRectangle

    widget_text: str | None = None
    widget_description: str | None = None
    widget_field_name: str | None = None
    widget_field_type: str | None = None
    widget_field_flags: int = 0
    widget_appearance_state: str | None = None


class PdfHyperlink(OrderedElement):
    rect: BoundingRectangle
    uri: AnyUrl | str | None = None

    widget_text: str | None = None
    widget_description: str | None = None

    @field_validator("uri", mode="before")
    @classmethod
    def parse_uri(cls, v: Any) -> AnyUrl | str | None:
        """Parse URI with AnyUrl for structured metadata, falling back to str.

        PDF hyperlinks may contain relative paths, internal bookmarks, or other
        URI forms that are not valid absolute URLs. These should not cause
        validation failures during document parsing.
        """
        if v is None:
            return v
        try:
            return AnyUrl(v)
        except Exception:
            return str(v)


class BitmapResource(OrderedElement):
    """Model representing a bitmap resource with positioning and URI information."""

    rect: BoundingRectangle
    mode: ImageRefMode = ImageRefMode.PLACEHOLDER
    image: ImageRef | None = None
    uri: AnyUrl | None = Field(default=None, deprecated="Use 'image' field instead.")

    def to_bottom_left_origin(self, page_height: float):
        """Convert the resource's coordinates to use bottom-left origin.

        Args:
            page_height: The height of the page
        """
        self.rect = self.rect.to_bottom_left_origin(page_height=page_height)

    def to_top_left_origin(self, page_height: float):
        """Convert the resource's coordinates to use top-left origin.

        Args:
            page_height: The height of the page
        """
        self.rect = self.rect.to_top_left_origin(page_height=page_height)


class PdfLine(ColorMixin, OrderedElement):
    """Model representing a line in a PDF document.

    .. deprecated::
        Use :class:`PdfShape` instead.
    """

    parent_id: int
    points: list[Coord2D]
    width: float = 1.0

    coord_origin: CoordOrigin = CoordOrigin.BOTTOMLEFT

    def __init__(self, **data):
        """Initialize PdfLine with a deprecation warning."""
        warnings.warn(
            "PdfLine is deprecated, use PdfShape instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(**data)


class PdfShape(OrderedElement):
    """Model representing a vector shape in a PDF document."""

    parent_id: int
    points: list[Coord2D]

    coord_origin: CoordOrigin = CoordOrigin.BOTTOMLEFT

    # graphics state
    has_graphics_state: bool = False

    line_width: float = -1.0
    miter_limit: float = -1.0

    line_cap: int = -1  # 0=butt, 1=round, 2=projecting square
    line_join: int = -1  # 0=miter, 1=round, 2=bevel

    dash_phase: float = 0.0
    dash_array: list[float] = []

    flatness: float = -1.0

    rgb_stroking: ColorRGBA = ColorRGBA(r=0, g=0, b=0, a=255)
    rgb_filling: ColorRGBA = ColorRGBA(r=0, g=0, b=0, a=255)

    # deprecated — use rgb_stroking / rgb_filling instead
    rgba: ColorRGBA | None = Field(
        default=None,
        deprecated="Use `rgb_stroking` and `rgb_filling` instead.",
    )
    width: float | None = Field(
        default=None,
        deprecated="Use `line_width` instead.",
    )

    def __len__(self) -> int:
        """Return the number of points in the line."""
        return len(self.points)

    def iterate_segments(
        self,
    ) -> Iterator[tuple[Coord2D, Coord2D]]:
        """Iterate through line segments defined by consecutive point pairs."""
        for k in range(len(self.points) - 1):
            yield (self.points[k], self.points[k + 1])

    def to_bottom_left_origin(self, page_height: float):
        """Convert the line's coordinates to use bottom-left origin.

        Args:
            page_height: The height of the page
        """
        if self.coord_origin == CoordOrigin.BOTTOMLEFT:
            return self
        elif self.coord_origin == CoordOrigin.TOPLEFT:
            for i, point in enumerate(self.points):
                self.points[i] = Coord2D(point[0], page_height - point[1])

            self.coord_origin = CoordOrigin.BOTTOMLEFT

    def to_top_left_origin(self, page_height: float):
        """Convert the line's coordinates to use top-left origin.

        Args:
            page_height: The height of the page
        """
        if self.coord_origin == CoordOrigin.TOPLEFT:
            return self
        elif self.coord_origin == CoordOrigin.BOTTOMLEFT:
            for i, point in enumerate(self.points):
                self.points[i] = Coord2D(point[0], page_height - point[1])

            self.coord_origin = CoordOrigin.TOPLEFT


class PageGeometry(BaseModel):
    """Model representing dimensions of a page."""

    angle: float
    rect: BoundingRectangle

    @property
    def width(self):
        """Get the width of the page."""
        # FIXME: think about angle, boundary_type and coord_origin ...
        return self.rect.width

    @property
    def height(self):
        """Get the height of the page."""
        # FIXME: think about angle, boundary_type and coord_origin ...
        return self.rect.height

    @property
    def origin(self):
        """Get the origin point of the page."""
        # FIXME: think about angle, boundary_type and coord_origin ...
        return (self.rect.to_bounding_box().l, self.rect.to_bounding_box().b)


class PdfPageGeometry(PageGeometry):
    """Extended dimensions model specific to PDF pages with boundary types."""

    boundary_type: Annotated[
        PdfPageBoundaryType,
        Field(
            description=(
                "The page boundary that `rect` was derived from. In "
                "`PdfPageGeometry`, `width`, `height` and `origin` are "
                "computed from `crop_bbox` regardless of this value."
            )
        ),
    ]

    art_bbox: Annotated[
        BoundingBox,
        Field(description=("PDF ArtBox: the extent of the page's meaningful content as intended by its creator.")),
    ]
    bleed_bbox: Annotated[
        BoundingBox,
        Field(
            description=(
                "PDF BleedBox: the clipping region for production output, "
                "including any bleed area beyond the trim boundary."
            )
        ),
    ]
    crop_bbox: Annotated[
        BoundingBox,
        Field(
            description=(
                "PDF CropBox: the region the page contents are clipped to "
                "when displayed or printed. This is the box `width`, `height` "
                "and `origin` are computed from."
            )
        ),
    ]
    media_bbox: Annotated[
        BoundingBox,
        Field(description=("PDF MediaBox: the full extent of the physical medium the page is to be printed on.")),
    ]
    trim_bbox: Annotated[
        BoundingBox,
        Field(description=("PDF TrimBox: the intended dimensions of the page after trimming.")),
    ]

    @property
    def width(self):
        """Get the width of the PDF page based on crop box."""
        # FIXME: think about angle, boundary_type and coord_origin ...
        return self.crop_bbox.width

    @property
    def height(self):
        """Get the height of the PDF page based on crop box."""
        # FIXME: think about angle, boundary_type and coord_origin ...
        return self.crop_bbox.height

    @property
    def origin(self):
        """Get the origin point of the PDF page based on crop box."""
        # FIXME: think about angle, boundary_type and coord_origin ...
        return (self.crop_bbox.l, self.crop_bbox.b)


class SegmentedPage(BaseModel):
    """Model representing a segmented page with text cells and resources."""

    dimension: Annotated[
        PageGeometry,
        Field(description="Geometry of the page this segmentation belongs to."),
    ]

    bitmap_resources: Annotated[
        list[BitmapResource],
        Field(description="Bitmap image resources found on the page."),
    ] = []

    char_cells: Annotated[
        _CellSeq | list[TextCell],
        Field(description="Text cells at character granularity.", union_mode="left_to_right"),
    ] = []
    word_cells: Annotated[
        _CellSeq | list[TextCell],
        Field(description="Text cells at word granularity.", union_mode="left_to_right"),
    ] = []
    textline_cells: Annotated[
        _CellSeq | list[TextCell],
        Field(description="Text cells at text-line granularity.", union_mode="left_to_right"),
    ] = []

    # These flags are set to differentiate if above lists of this SegmentedPage
    # are empty (page had no content) or if they have not been computed (i.e. textline_cells may be present
    # but word_cells are not)
    has_chars: Annotated[
        bool,
        Field(
            description=(
                "Whether character extraction has been computed. When False, "
                "`char_cells` being empty means extraction was not attempted; "
                "when True, `char_cells` being empty means the page had no "
                "extractable characters."
            )
        ),
    ] = False
    has_words: Annotated[
        bool,
        Field(
            description=(
                "Whether word extraction has been computed. When False, "
                "`word_cells` being empty means extraction was not attempted; "
                "when True, `word_cells` being empty means the page had no "
                "extractable words."
            )
        ),
    ] = False
    has_lines: Annotated[
        bool,
        Field(
            description=(
                "Whether text-line extraction has been computed. When False, "
                "`textline_cells` being empty means extraction was not "
                "attempted; when True, `textline_cells` being empty means the "
                "page had no extractable text lines."
            )
        ),
    ] = False

    image: Annotated[
        ImageRef | None,
        Field(description="Rendered image of the page, if available."),
    ] = None

    widgets: Annotated[
        list[PdfWidget],
        Field(description="Interactive PDF form widgets found on the page."),
    ] = []
    hyperlinks: Annotated[
        list[PdfHyperlink],
        Field(description="Hyperlink annotations found on the page."),
    ] = []

    @model_validator(mode="after")
    def validate_page(self) -> "SegmentedPage":
        """Validate page."""
        if len(self.textline_cells) > 0:
            self.has_lines = True
        if len(self.word_cells) > 0:
            self.has_words = True
        if len(self.char_cells) > 0:
            self.has_chars = True

        return self

    @field_serializer("char_cells", "word_cells", "textline_cells", mode="wrap")
    def _serialize_cells(self, value: Sequence[TextCell], handler: SerializerFunctionWrapHandler):
        # no return annotation: it would replace the fields' serialization JSON schema
        return handler(value if isinstance(value, list) else list(value))

    def iterate_cells(self, unit_type: TextCellUnit) -> Iterator[TextCell]:
        """Iterate through text cells of the specified unit type.

        Args:
            unit_type: Type of text unit to iterate through

        Returns:
            Iterator of text cells

        Raises:
            ValueError: If an incompatible unit type is provided
        """
        if unit_type == TextCellUnit.CHAR:
            yield from self.char_cells

        elif unit_type == TextCellUnit.WORD:
            yield from self.word_cells

        elif unit_type == TextCellUnit.LINE:
            yield from self.textline_cells

        else:
            raise ValueError(f"incompatible {unit_type}")


class SegmentedPdfPage(SegmentedPage):
    """Extended segmented page model specific to PDF documents."""

    # Redefine typing to use PdfPageDimensions
    dimension: PdfPageGeometry

    lines: list[PdfLine] = Field(
        default=[],
        deprecated="Use `shapes` instead.",
    )
    shapes: list[PdfShape] = []

    # Redefine typing of elements to include PdfTextCell
    char_cells: Annotated[_CellSeq | list[PdfTextCell | TextCell], Field(union_mode="left_to_right")]
    word_cells: Annotated[_CellSeq | list[PdfTextCell | TextCell], Field(union_mode="left_to_right")]
    textline_cells: Annotated[_CellSeq | list[PdfTextCell | TextCell], Field(union_mode="left_to_right")]

    def get_cells_in_bbox(
        self, cell_unit: TextCellUnit, bbox: BoundingBox, ios: float = 0.8
    ) -> list[PdfTextCell | TextCell]:
        """Get text cells that are within the specified bounding box.

        Args:
            cell_unit: Type of text unit to check
            bbox: Bounding box to check against
            ios: Minimum intersection over self ratio

        Returns:
            List of text cells within the bounding box
        """
        cells = []
        seq = {
            TextCellUnit.CHAR: self.char_cells,
            TextCellUnit.WORD: self.word_cells,
            TextCellUnit.LINE: self.textline_cells,
        }.get(cell_unit)
        source: Iterable[TextCell]
        if isinstance(seq, TextCellSequence) and ios >= 0:  # ios < 0 also accepts cells that do not overlap
            source = (seq[i] for i in seq.indices_in_bbox(bbox, self.dimension.height))
        else:
            source = self.iterate_cells(cell_unit)
        for page_cell in source:
            pc = copy.deepcopy(page_cell)
            # Bring cell_bbox coord origin to the same as input bbox.coord_origin:
            if page_cell.rect.coord_origin != bbox.coord_origin:
                if bbox.coord_origin == CoordOrigin.TOPLEFT:
                    pc.rect = pc.rect.to_top_left_origin(self.dimension.height)
                elif bbox.coord_origin == CoordOrigin.BOTTOMLEFT:
                    pc.rect = pc.rect.to_bottom_left_origin(self.dimension.height)
            cell_bbox = pc.to_bounding_box()
            if cell_bbox.intersection_over_self(bbox) > ios:
                cells.append(pc)
        return cells

    def export_to_dict(self) -> dict[str, Any]:
        """Export the page data to a dictionary.

        Returns:
            Dictionary representation of the page
        """
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)

    def save_as_json(
        self,
        filename: str | Path,
        indent: int = 2,
    ):
        """Save the page data as a JSON file.

        Args:
            filename: Path to save the JSON file
            indent: Indentation level for JSON formatting
        """
        if isinstance(filename, str):
            filename = Path(filename)
        out = self.export_to_dict()
        filename.write_text(json.dumps(out, indent=indent), encoding="utf-8")

    @classmethod
    def load_from_json(cls, filename: str | Path) -> "SegmentedPdfPage":
        """Load page data from a JSON file.

        Args:
            filename: Path to the JSON file

        Returns:
            Instantiated SegmentedPdfPage object
        """
        if isinstance(filename, str):
            filename = Path(filename)
        return cls.model_validate_json(filename.read_text(encoding="utf-8"))

    def crop_text(self, cell_unit: TextCellUnit, bbox: BoundingBox, eps: float = 1.0) -> str:
        """Extract text from cells within the specified bounding box.

        Args:
            cell_unit: Type of text unit to extract
            bbox: Bounding box to extract from
            eps: Epsilon value for position comparison
        Returns:
            Extracted text from the cells
        """
        selection = []
        for page_cell in self.iterate_cells(cell_unit):
            cell_bbox = page_cell.rect.to_bottom_left_origin(page_height=self.dimension.height).to_bounding_box()

            if bbox.l <= cell_bbox.l and cell_bbox.r <= bbox.r and bbox.b <= cell_bbox.b and cell_bbox.t <= bbox.t:
                selection.append(page_cell.copy())

        selection = sorted(selection, key=lambda x: x.index)

        text = ""
        for i, cell in enumerate(selection):
            if i == 0:
                text += cell.text
            else:
                prev = selection[i - 1]

                if abs(cell.rect.r_x0 - prev.rect.r_x1) < eps and abs(cell.rect.r_y0 - prev.rect.r_y1) < eps:
                    text += cell.text
                else:
                    text += " "
                    text += cell.text
        return text

    def export_to_textlines(
        self,
        cell_unit: TextCellUnit,
        add_location: bool = True,
        add_fontkey: bool = False,
        add_fontname: bool = True,
        add_text_direction: bool = True,
    ) -> list[str]:
        """Export text cells as formatted text lines.

        Args:
            cell_unit: Type of text unit to export
            add_location: Whether to include position information
            add_fontkey: Whether to include font key information
            add_fontname: Whether to include font name information

        Returns:
            List of formatted text lines
        """
        lines: list[str] = []
        for cell in self.iterate_cells(cell_unit):
            line = ""
            if add_location:
                line += f"({cell.rect.r_x0:06.02f}, {cell.rect.r_y0:06.02f}) "
                line += f"({cell.rect.r_x1:06.02f}, {cell.rect.r_y1:06.02f}) "
                line += f"({cell.rect.r_x2:06.02f}, {cell.rect.r_y2:06.02f}) "
                line += f"({cell.rect.r_x3:06.02f}, {cell.rect.r_y3:06.02f}) "

            if add_fontkey and isinstance(cell, PdfTextCell):
                line += f"{cell.font_key:>10} "

            if add_fontname and isinstance(cell, PdfTextCell):
                line += f"{cell.font_name:>10} "

            if add_text_direction and isinstance(cell, PdfTextCell):
                line += f"{cell.text_direction} "

            line += f"{cell.text}"
            lines.append(line)

        return lines

    def render_as_image(
        self,
        cell_unit: TextCellUnit,
        boundary_type: PdfPageBoundaryType = PdfPageBoundaryType.CROP_BOX,  # media_box
        draw_cells_bbox: bool = False,
        draw_cells_text: bool = True,
        draw_cells_bl: bool = False,
        draw_cells_tr: bool = False,
        cell_outline: str = "black",
        cell_color: str = "cyan",
        cell_alpha: float = 1.0,
        cell_bl_color: str = "red",
        cell_bl_outline: str = "red",
        cell_bl_alpha: float = 1.0,
        cell_bl_radius: float = 3.0,
        cell_tr_color: str = "green",
        cell_tr_outline: str = "green",
        cell_tr_alpha: float = 1.0,
        cell_tr_radius: float = 3.0,
        draw_bitmap_resources: bool = True,
        bitmap_resources_outline: str = "black",
        bitmap_resources_fill: str = "yellow",
        bitmap_resources_alpha: float = 1.0,
        draw_shapes: bool = True,
        shape_color: str = "black",
        shape_width: int = 1,
        shape_alpha: float = 1.0,
        draw_annotations: bool = True,
        annotations_outline: str = "white",
        annotations_color: str = "green",
        annotations_alpha: float = 0.5,
        draw_widgets: bool = True,
        widgets_outline: str = "blue",
        widgets_fill: str = "blue",
        widgets_alpha: float = 0.3,
        draw_hyperlinks: bool = True,
        hyperlinks_outline: str = "orange",
        hyperlinks_fill: str = "orange",
        hyperlinks_alpha: float = 0.3,
        draw_crop_box: bool = True,
        cropbox_outline: str = "red",
        cropbox_width: int = 3,
        cropbox_alpha: float = 1.0,
    ) -> PILImage.Image:
        """Render the page as an image with various visualization options.

        Args:
            cell_unit: Type of text unit to render
            boundary_type: Type of page boundary to use
            draw_cells_bbox: Whether to draw bounding boxes for cells
            draw_cells_text: Whether to draw text content of cells
            draw_cells_bl: Whether to draw bottom left points of cells
            draw_cells_tr: Whether to draw top right points of cells
            cell_outline: Color for cell outlines
            cell_color: Fill color for cells
            cell_alpha: Alpha value for cell visualization
            cell_bl_color: Color for bottom left points
            cell_bl_outline: Outline color for bottom left points
            cell_bl_alpha: Alpha value for bottom left points
            cell_bl_radius: Radius for bottom left points
            cell_tr_color: Color for top right points
            cell_tr_outline: Outline color for top right points
            cell_tr_alpha: Alpha value for top right points
            cell_tr_radius: Radius for top right points
            draw_bitmap_resources: Whether to draw bitmap resources
            bitmap_resources_outline: Outline color for bitmap resources
            bitmap_resources_fill: Fill color for bitmap resources
            bitmap_resources_alpha: Alpha value for bitmap resources
            draw_shapes: Whether to draw shapes
            shape_color: Color for shapes
            shape_width: Width for shapes
            shape_alpha: Alpha value for shapes
            draw_annotations: Whether to draw annotations
            annotations_outline: Outline color for annotations
            annotations_color: Fill color for annotations
            annotations_alpha: Alpha value for annotations
            draw_widgets: Whether to draw PDF widgets
            widgets_outline: Outline color for widgets
            widgets_fill: Fill color for widgets
            widgets_alpha: Alpha value for widgets
            draw_hyperlinks: Whether to draw PDF hyperlinks
            hyperlinks_outline: Outline color for hyperlinks
            hyperlinks_fill: Fill color for hyperlinks
            hyperlinks_alpha: Alpha value for hyperlinks
            draw_crop_box: Whether to draw crop box
            cropbox_outline: Color for crop box outline
            cropbox_width: Width for crop box outline
            cropbox_alpha: Alpha value for crop box

        Returns:
            PIL Image of the rendered page
        """
        for _ in [
            cell_alpha,
            cell_bl_alpha,
            cell_tr_alpha,
            bitmap_resources_alpha,
            shape_alpha,
            annotations_alpha,
            widgets_alpha,
            hyperlinks_alpha,
            cropbox_alpha,
        ]:
            if _ < 0 or 1.0 < _:
                logging.error(f"alpha value {_} needs to be in [0, 1]")
                _ = max(0, min(1.0, _))

        page_bbox = self.dimension.crop_bbox

        page_width = page_bbox.width
        page_height = page_bbox.height

        # Create a blank white image with RGBA mode
        result = PILImage.new("RGBA", (round(page_width), round(page_height)), (255, 255, 255, 255))
        draw = ImageDraw.Draw(result)

        # Draw each rectangle by connecting its four points
        if draw_bitmap_resources:
            draw = self._render_bitmap_resources(
                result=result,
                draw=draw,
                page_height=page_height,
                bitmap_resources_fill=bitmap_resources_fill,
                bitmap_resources_outline=bitmap_resources_outline,
                bitmap_resources_alpha=bitmap_resources_alpha,
            )

        if draw_shapes:
            draw = self._render_shapes(
                draw=draw,
                page_height=page_height,
                shape_color=shape_color,
                shape_alpha=shape_alpha,
                shape_width=shape_width,
            )

        if draw_widgets:
            draw = self._render_widgets(
                draw=draw,
                page_height=page_height,
                widgets_fill=widgets_fill,
                widgets_outline=widgets_outline,
                widgets_alpha=widgets_alpha,
            )

        if draw_hyperlinks:
            draw = self._render_hyperlinks(
                draw=draw,
                page_height=page_height,
                hyperlinks_fill=hyperlinks_fill,
                hyperlinks_outline=hyperlinks_outline,
                hyperlinks_alpha=hyperlinks_alpha,
            )

        if draw_cells_text:
            result = self._render_cells_text(cell_unit=cell_unit, img=result, page_height=page_height)

        elif draw_cells_bbox:
            self._render_cells_bbox(
                cell_unit=cell_unit,
                draw=draw,
                page_height=page_height,
                cell_fill=cell_color,
                cell_outline=cell_outline,
                cell_alpha=cell_alpha,
            )

        if draw_cells_bl:
            self._draw_cells_bl(
                cell_unit=cell_unit,
                draw=draw,
                page_height=page_height,
                cell_bl_color=cell_bl_color,
                cell_bl_outline=cell_bl_outline,
                cell_bl_alpha=cell_bl_alpha,
                cell_bl_radius=cell_bl_radius,
            )

        if draw_cells_tr:
            self._draw_cells_tr(
                cell_unit=cell_unit,
                draw=draw,
                page_height=page_height,
                cell_tr_color=cell_tr_color,
                cell_tr_outline=cell_tr_outline,
                cell_tr_alpha=cell_tr_alpha,
                cell_tr_radius=cell_tr_radius,
            )

        return result

    def _get_rgba(self, name: str, alpha: float):
        """Get RGBA tuple from color name and alpha value.

        Args:
            name: Color name
            alpha: Alpha value between 0 and 1

        Returns:
            RGBA tuple

        Raises:
            AssertionError: If alpha is out of range
        """
        assert 0.0 <= alpha and alpha <= 1.0, "0.0 <= alpha and alpha <= 1.0"
        rgba = ImageColor.getrgb(name) + (int(alpha * 255),)
        return rgba

    def _render_bitmap_resources(
        self,
        result: PILImage.Image,
        draw: ImageDraw.ImageDraw,
        page_height: float,
        bitmap_resources_fill: str,
        bitmap_resources_outline: str,
        bitmap_resources_alpha: float,
    ) -> ImageDraw.ImageDraw:
        """Render bitmap resources on the page.

        Args:
            result: PIL Image to paste bitmap images onto
            draw: PIL ImageDraw object
            page_height: Height of the page
            bitmap_resources_fill: Fill color for bitmap resources
            bitmap_resources_outline: Outline color for bitmap resources
            bitmap_resources_alpha: Alpha value for bitmap resources

        Returns:
            Updated ImageDraw object
        """
        for bitmap_resource in self.bitmap_resources:
            rect_tl = bitmap_resource.rect.to_top_left_origin(page_height=page_height)
            poly = rect_tl.to_polygon()

            if bitmap_resource.image is not None:
                pil_img = bitmap_resource.image.pil_image
                if pil_img is not None:
                    bbox = rect_tl.to_bounding_box()
                    x0 = round(bbox.l)
                    y0 = round(bbox.t)
                    x1 = round(bbox.r)
                    y1 = round(bbox.b)
                    resized = pil_img.resize((x1 - x0, y1 - y0))
                    result.paste(resized, (x0, y0))
                    continue

            fill = self._get_rgba(name=bitmap_resources_fill, alpha=bitmap_resources_alpha)
            outline = self._get_rgba(name=bitmap_resources_outline, alpha=bitmap_resources_alpha)

            draw.polygon(poly, outline=outline, fill=fill)

        return draw

    def _render_cells_bbox(
        self,
        cell_unit: TextCellUnit,
        draw: ImageDraw.ImageDraw,
        page_height: float,
        cell_fill: str,
        cell_outline: str,
        cell_alpha: float,
    ) -> ImageDraw.ImageDraw:
        """Render bounding boxes for text cells.

        Args:
            cell_unit: Type of text unit to render
            draw: PIL ImageDraw object
            page_height: Height of the page
            cell_fill: Fill color for cells
            cell_outline: Outline color for cells
            cell_alpha: Alpha value for cells

        Returns:
            Updated ImageDraw object
        """
        fill = self._get_rgba(name=cell_fill, alpha=cell_alpha)
        outline = self._get_rgba(name=cell_outline, alpha=cell_alpha)

        # Draw each rectangle by connecting its four points
        for page_cell in self.iterate_cells(unit_type=cell_unit):
            poly = page_cell.rect.to_top_left_origin(page_height=page_height).to_polygon()
            draw.polygon(poly, outline=outline, fill=fill)

        return draw

    def _render_widgets(
        self,
        draw: ImageDraw.ImageDraw,
        page_height: float,
        widgets_fill: str,
        widgets_outline: str,
        widgets_alpha: float,
    ) -> ImageDraw.ImageDraw:
        """Render PDF widgets on the page.

        Args:
            draw: PIL ImageDraw object
            page_height: Height of the page
            widgets_fill: Fill color for widgets
            widgets_outline: Outline color for widgets
            widgets_alpha: Alpha value for widgets

        Returns:
            Updated ImageDraw object
        """
        fill = self._get_rgba(name=widgets_fill, alpha=widgets_alpha)
        outline = self._get_rgba(name=widgets_outline, alpha=widgets_alpha)

        for widget in self.widgets:
            poly = widget.rect.to_top_left_origin(page_height=page_height).to_polygon()
            draw.polygon(poly, outline=outline, fill=fill)

        return draw

    def _render_hyperlinks(
        self,
        draw: ImageDraw.ImageDraw,
        page_height: float,
        hyperlinks_fill: str,
        hyperlinks_outline: str,
        hyperlinks_alpha: float,
    ) -> ImageDraw.ImageDraw:
        """Render PDF hyperlinks on the page.

        Args:
            draw: PIL ImageDraw object
            page_height: Height of the page
            hyperlinks_fill: Fill color for hyperlinks
            hyperlinks_outline: Outline color for hyperlinks
            hyperlinks_alpha: Alpha value for hyperlinks

        Returns:
            Updated ImageDraw object
        """
        fill = self._get_rgba(name=hyperlinks_fill, alpha=hyperlinks_alpha)
        outline = self._get_rgba(name=hyperlinks_outline, alpha=hyperlinks_alpha)

        for hyperlink in self.hyperlinks:
            poly = hyperlink.rect.to_top_left_origin(page_height=page_height).to_polygon()
            draw.polygon(poly, outline=outline, fill=fill)

        return draw

    def _draw_text_in_rectangle(
        self,
        img: PILImage.Image,
        rect: BoundingRectangle,
        text: str,
        font: FreeTypeFont | ImageFont.ImageFont | None = None,
        fill: str = "black",
    ) -> PILImage.Image:
        """Draw text within a rectangular boundary with rotation.

        Args:
            img: PIL Image to draw on
            rect: Rectangle defining the text boundary
            text: Text content to draw
            font: Font to use for drawing text
            fill: Text color

        Returns:
            Updated PIL Image
        """
        width = round(rect.width)
        height = round(rect.height)
        rot_angle = rect.angle_360

        centre = rect.centre
        centre_x, centre_y = round(centre[0]), round(centre[1])

        # print(f"width: {width}, height: {height}, angle: {rot_angle}, text: {text}")

        if width <= 2 or height <= 2:
            # logging.warning(f"skipping to draw text
            # (width: {x1-x0}, height: {y1-y0}): {text}")
            return img

        # Use the default font if no font is provided
        if font is None:
            font = ImageFont.load_default()

        # Create a temporary image for the text
        tmp_img = PILImage.new("RGBA", (1, 1), (255, 255, 255, 0))  # Dummy size
        tmp_draw = ImageDraw.Draw(tmp_img)
        _, _, text_width, text_height = tmp_draw.textbbox((0, 0), text=text, font=font)

        # Create a properly sized temporary image
        text_img = PILImage.new("RGBA", (round(text_width), round(text_height)), (255, 255, 255, 255))
        text_draw = ImageDraw.Draw(text_img)
        text_draw.text((0, 0), text, font=font, fill=(0, 0, 0, 255))

        # Resize image
        text_img = text_img.resize((width, height), PILImage.Resampling.LANCZOS)

        # Rotate img_1
        rotated_img = text_img.rotate(rot_angle, expand=True)

        # Compute new position for pasting
        rotated_w, rotated_h = rotated_img.size
        paste_x = centre_x - rotated_w // 2
        paste_y = centre_y - rotated_h // 2

        # Paste rotated image onto img_2
        img.paste(rotated_img, (paste_x, paste_y), rotated_img)

        return img

    def _render_cells_text(self, cell_unit: TextCellUnit, img: PILImage.Image, page_height: float) -> PILImage.Image:
        """Render text content of cells on the image.

        Args:
            cell_unit: Type of text unit to render
            img: PIL Image to draw on
            page_height: Height of the page

        Returns:
            Updated PIL Image
        """
        # Draw each rectangle by connecting its four points
        for page_cell in self.iterate_cells(unit_type=cell_unit):
            rect = page_cell.rect.to_top_left_origin(page_height=page_height)
            img = self._draw_text_in_rectangle(
                img=img,
                rect=rect,
                text=page_cell.text,
            )

        return img

    def _draw_cells_bl(
        self,
        cell_unit: TextCellUnit,
        draw: ImageDraw.ImageDraw,
        page_height: float,
        cell_bl_color: str,
        cell_bl_outline: str,
        cell_bl_alpha: float,
        cell_bl_radius: float,
    ) -> ImageDraw.ImageDraw:
        """Draw bottom-left points of text cells.

        Args:
            cell_unit: Type of text unit to render
            draw: PIL ImageDraw object
            page_height: Height of the page
            cell_bl_color: Fill color for bottom-left points
            cell_bl_outline: Outline color for bottom-left points
            cell_bl_alpha: Alpha value for bottom-left points
            cell_bl_radius: Radius for bottom-left points

        Returns:
            Updated ImageDraw object
        """
        fill = self._get_rgba(name=cell_bl_color, alpha=cell_bl_alpha)
        outline = self._get_rgba(name=cell_bl_outline, alpha=cell_bl_alpha)

        # Draw each rectangle by connecting its four points
        for page_cell in self.iterate_cells(unit_type=cell_unit):
            poly = page_cell.rect.to_top_left_origin(page_height=page_height).to_polygon()
            # Define the bounding box for the dot
            dot_bbox = [
                (poly[0][0] - cell_bl_radius, poly[0][1] - cell_bl_radius),
                (poly[0][0] + cell_bl_radius, poly[0][1] + cell_bl_radius),
            ]

            # Draw the red dot
            draw.ellipse(dot_bbox, fill=fill, outline=outline)

        return draw

    def _draw_cells_tr(
        self,
        cell_unit: TextCellUnit,
        draw: ImageDraw.ImageDraw,
        page_height: float,
        cell_tr_color: str,
        cell_tr_outline: str,
        cell_tr_alpha: float,
        cell_tr_radius: float,
    ) -> ImageDraw.ImageDraw:
        """Draw top-right points of text cells.

        Args:
            cell_unit: Type of text unit to render
            draw: PIL ImageDraw object
            page_height: Height of the page
            cell_tr_color: Fill color for top-right points
            cell_tr_outline: Outline color for top-right points
            cell_tr_alpha: Alpha value for top-right points
            cell_tr_radius: Radius for top-right points

        Returns:
            Updated ImageDraw object
        """
        fill = self._get_rgba(name=cell_tr_color, alpha=cell_tr_alpha)
        outline = self._get_rgba(name=cell_tr_outline, alpha=cell_tr_alpha)

        # Draw each rectangle by connecting its four points
        for page_cell in self.iterate_cells(unit_type=cell_unit):
            poly = page_cell.rect.to_top_left_origin(page_height=page_height).to_polygon()
            # Define the bounding box for the dot
            dot_bbox = [
                (poly[0][0] - cell_tr_radius, poly[0][1] - cell_tr_radius),
                (poly[0][0] + cell_tr_radius, poly[0][1] + cell_tr_radius),
            ]

            # Draw the red dot
            draw.ellipse(dot_bbox, fill=fill, outline=outline)

        return draw

    def _render_shapes(
        self,
        draw: ImageDraw.ImageDraw,
        page_height: float,
        shape_color: str,
        shape_alpha: float,
        shape_width: float,
    ) -> ImageDraw.ImageDraw:
        """Render shapes on the page.

        Args:
            draw: PIL ImageDraw object
            page_height: Height of the page
            shape_color: Default color for shapes (used as fallback)
            shape_alpha: Alpha value for shapes
            shape_width: Default width for shapes (used as fallback)

        Returns:
            Updated ImageDraw object
        """
        # Draw each shape using its own stroking/filling colors
        for shape in self.shapes:
            shape.to_top_left_origin(page_height=page_height)

            stroking_rgba = shape.rgb_stroking.as_tuple()
            filling_rgba = shape.rgb_filling.as_tuple()

            width = max(1, round(shape.line_width)) if shape.line_width > 0 else max(1, round(shape_width))

            # If the shape is closed (first and last points coincide), fill it
            if len(shape.points) >= 3 and shape.points[0] == shape.points[-1]:
                poly = [(p.x, p.y) for p in shape.points]
                draw.polygon(poly, outline=stroking_rgba, fill=filling_rgba)
            else:
                for segment in shape.iterate_segments():
                    draw.line(
                        (segment[0][0], segment[0][1], segment[1][0], segment[1][1]),
                        fill=stroking_rgba,
                        width=width,
                    )

        return draw


class PdfMetaData(BaseModel):
    """Model representing PDF metadata extracted from XML."""

    xml: str = ""

    data: dict[str, str] = {}

    def initialise(self):
        """Initialize metadata by parsing the XML content."""
        # Define the regex pattern
        pattern = r"\<([a-zA-Z]+)\:([a-zA-Z]+)\>(.+?)\<\/([a-zA-Z]+)\:([a-zA-Z]+)\>"

        # Find all matches
        matches = re.findall(pattern, self.xml)

        # Process matches
        for _ in matches:
            namespace_open, tag_open, content, namespace_close, tag_close = _
            if namespace_open == namespace_close and tag_open == tag_close:
                _logger.debug(f"Namespace: {namespace_open}, Tag: {tag_open}, Content: {content}")
                self.data[tag_open] = content


class PdfDestinationKind(str, Enum):
    """Enumeration of explicit destination syntaxes (ISO 32000-1, 12.3.2.2, Table 151)."""

    XYZ = "XYZ"
    FIT = "FIT"
    FIT_H = "FIT_H"
    FIT_V = "FIT_V"
    FIT_R = "FIT_R"
    FIT_B = "FIT_B"
    FIT_BH = "FIT_BH"
    FIT_BV = "FIT_BV"
    UNKNOWN = "UNKNOWN"

    def __str__(self) -> str:
        """Return string representation of the enum value."""
        return str(self.value)


class PdfDestination(BaseModel):
    """Model representing a resolved destination in a PDF document (ISO 32000-1, 12.3.2).

    ``point`` is expressed in the target page's own coordinate frame, that is the frame that
    page's cells are reported in. It is ``None`` when the destination kind carries no position
    (``FIT``, ``FIT_B``) or when the PDF left the coordinate unspecified -- the specification
    allows a ``null`` coordinate, meaning "retain the current value".

    ``page_size`` is the target page in that same frame, so the coordinate origin can be
    changed without loading the page.
    """

    page_no: PageNumber
    kind: PdfDestinationKind = PdfDestinationKind.UNKNOWN

    point: Coord2D | None = None
    coord_origin: CoordOrigin = CoordOrigin.BOTTOMLEFT

    page_size: Size

    def to_top_left_origin(self) -> "PdfDestination":
        """Return this destination with a top-left coordinate origin."""
        return self._with_coord_origin(CoordOrigin.TOPLEFT)

    def to_bottom_left_origin(self) -> "PdfDestination":
        """Return this destination with a bottom-left coordinate origin."""
        return self._with_coord_origin(CoordOrigin.BOTTOMLEFT)

    def _with_coord_origin(self, coord_origin: CoordOrigin) -> "PdfDestination":
        if coord_origin == self.coord_origin:
            return self.model_copy()

        point = self.point
        if point is not None:
            point = Coord2D(x=point.x, y=self.page_size.height - point.y)

        return PdfDestination(
            page_no=self.page_no,
            kind=self.kind,
            point=point,
            coord_origin=coord_origin,
            page_size=self.page_size,
        )


class PdfTableOfContents(BaseModel):
    """Model representing a PDF table of contents entry with hierarchical structure."""

    text: str
    orig: str = ""

    marker: str = ""

    destination: PdfDestination | None = None

    children: list["PdfTableOfContents"] = []

    def iterate(self) -> Iterator[tuple[int, "PdfTableOfContents"]]:
        """Iterate over the descendants of this entry, depth-first in document order.

        This entry itself is not yielded and its direct children are at level 0, matching the
        convention that a document's outline hangs under a single synthetic root entry.

        An explicit stack is used rather than recursion: outlines nesting hundreds of levels
        deep occur in real documents, and malformed ones can nest further still.

        Returns:
            Iterator of (level, entry) tuples.
        """
        stack: list[tuple[int, PdfTableOfContents]] = [(0, child) for child in reversed(self.children)]
        while stack:
            level, entry = stack.pop()
            yield level, entry
            stack.extend((level + 1, child) for child in reversed(entry.children))

    def export_to_dict(self, mode: str = "json") -> dict[str, Any]:
        """Export the table of contents to a dictionary.

        Args:
            mode: Serialization mode

        Returns:
            Dictionary representation of the table of contents
        """
        return self.model_dump(mode=mode, by_alias=True, exclude_none=True)

    def save_as_json(self, filename: str | Path, indent: int = 2):
        """Save the table of contents as a JSON file.

        Args:
            filename: Path to save the JSON file
            indent: Indentation level for JSON formatting
        """
        if isinstance(filename, str):
            filename = Path(filename)
        out = self.export_to_dict()
        filename.write_text(json.dumps(out, indent=indent), encoding="utf-8")

    @classmethod
    def load_from_json(cls, filename: str | Path) -> "PdfTableOfContents":
        """Load table of contents from a JSON file.

        Args:
            filename: Path to the JSON file

        Returns:
            Instantiated PdfTableOfContents object
        """
        if isinstance(filename, str):
            filename = Path(filename)
        return cls.model_validate_json(filename.read_text(encoding="utf-8"))


class ParsedPdfDocument(BaseModel):
    """Model representing a completely parsed PDF document with all components."""

    pages: dict[PageNumber, SegmentedPdfPage] = {}

    meta_data: PdfMetaData | None = None
    table_of_contents: PdfTableOfContents | None = None

    def iterate_pages(
        self,
    ) -> Iterator[tuple[int, SegmentedPdfPage]]:
        """Iterate through all pages in the document.

        Returns:
            Iterator of (page number, page) tuples
        """
        yield from self.pages.items()

    def export_to_dict(
        self,
        mode: str = "json",
    ) -> dict[str, Any]:
        """Export the document to a dictionary.

        Args:
            mode: Serialization mode

        Returns:
            Dictionary representation of the document
        """
        return self.model_dump(mode=mode, by_alias=True, exclude_none=True)

    def save_as_json(self, filename: str | Path, indent: int = 2):
        """Save the document as a JSON file.

        Args:
            filename: Path to save the JSON file
            indent: Indentation level for JSON formatting
        """
        if isinstance(filename, str):
            filename = Path(filename)
        out = self.export_to_dict()
        filename.write_text(json.dumps(out, indent=indent), encoding="utf-8")

    @classmethod
    def load_from_json(cls, filename: str | Path) -> "ParsedPdfDocument":
        """Load document from a JSON file.

        Args:
            filename: Path to the JSON file

        Returns:
            Instantiated ParsedPdfDocument object
        """
        if isinstance(filename, str):
            filename = Path(filename)
        return cls.model_validate_json(filename.read_text(encoding="utf-8"))
