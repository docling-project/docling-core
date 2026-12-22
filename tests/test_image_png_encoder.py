"""Tests for the PNG encoder that ``ImageRef.from_pil`` picks for an image."""

import base64
import struct
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from docling_core.types.doc import ImageRef
from docling_core.types.doc.common import reference

PAGE = Path("tests/data/viz/2408.09869v3_enriched_viz_p2.png")

needs_both_encoders = pytest.mark.skipif(
    not (reference.CV2_INSTALLED and reference.PILLOW_HAS_ZLIB_NG),
    reason="needs OpenCV and a Pillow build with zlib-ng",
)


@pytest.fixture(params=["zlib-ng", "no zlib-ng"])
def encoder(request, monkeypatch) -> str:
    """Run a test as installed, and then as if Pillow was not built with zlib-ng."""
    if request.param == "no zlib-ng":
        monkeypatch.setattr(reference, "PILLOW_HAS_ZLIB_NG", False)
    return request.param


def _photo(mode: str) -> Image.Image:
    pixels = np.random.default_rng(0).integers(0, 256, (90, 120, 4), dtype="uint8")
    return Image.fromarray(pixels, "RGBA").convert(mode)


def _png(image: Image.Image) -> bytes:
    return base64.b64decode(str(ImageRef.from_pil(image, dpi=72).uri).split(",", 1)[1])


def _chunks(png: bytes) -> set[str]:
    position, names = 8, set()
    while position < len(png):
        (length,) = struct.unpack_from(">I", png, position)
        names.add(png[position + 4 : position + 8].decode())
        position += length + 12
    return names


@pytest.mark.parametrize(
    "image",
    [
        _photo("RGB"),
        _photo("RGBA"),
        _photo("L"),
        Image.new("RGB", (90, 70), "white"),
        Image.new("RGBA", (90, 70), (10, 20, 30, 0)),
        Image.new("L", (90, 70), 200),
        _photo("RGB").resize((1, 40)),
        _photo("RGB").resize((40, 1)),
    ],
    ids=["RGB photo", "RGBA photo", "L photo", "flat RGB", "flat RGBA", "flat L", "one column", "one row"],
)
def test_the_png_holds_the_pixels_and_nothing_else(encoder: str, image: Image.Image) -> None:
    image = image.copy()
    image.info = {"icc_profile": b"profile", "dpi": (300, 300)}
    if image.mode != "RGBA":
        image.info["transparency"] = 200 if image.mode == "L" else (255, 255, 255)

    png = _png(image)

    with Image.open(BytesIO(png)) as decoded:
        assert (decoded.mode, decoded.size) == (image.mode, image.size)
        assert decoded.tobytes() == image.tobytes()
    if reference.CV2_INSTALLED:
        assert _chunks(png) == {"IHDR", "IDAT", "IEND"}


def test_a_palette_image_keeps_its_transparent_color(encoder: str) -> None:
    image = Image.new("P", (20, 10), 3)
    image.putpalette([0, 0, 0, 10, 10, 10, 20, 20, 20, 30, 30, 30])
    image.info["transparency"] = 3

    with Image.open(BytesIO(_png(image))) as decoded:
        assert decoded.mode == "P"
        assert decoded.convert("RGBA").getpixel((0, 0)) == (30, 30, 30, 0)


@needs_both_encoders
def test_a_document_page_does_not_get_larger_with_zlib_ng(monkeypatch) -> None:
    """zlib-ng finds fewer matches in flat RGB images, and would make this page a fifth larger."""
    with Image.open(PAGE) as page:
        size = len(_png(page))
        monkeypatch.setattr(reference, "PILLOW_HAS_ZLIB_NG", False)
        assert size <= len(_png(page)) * 1.02


@needs_both_encoders
@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_a_photo_is_not_sent_to_the_slower_encoder(monkeypatch, mode: str) -> None:
    def refuse(image: Image.Image) -> str:
        raise AssertionError("The photo went to OpenCV.")

    monkeypatch.setattr(ImageRef, "_to_img_str_cv2", staticmethod(refuse))

    assert _png(_photo(mode))
