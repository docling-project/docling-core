"""Tests for the per-page record of OCR orientation decisions (schema 1.14).

An OCR engine may report that a region of a page is turned, and may read the
region both ways before choosing.  ``PageItem.ocr_orientation`` records, for
each OCR region, what the engine reported, how each reading scored, and which
orientation was applied, so a reviewer can find a wrong choice without
re-running the conversion.
"""

import pytest
from pydantic import ValidationError

from docling_core.types.doc import (
    BoundingBox,
    DoclingDocument,
    OcrOrientationDecision,
    OcrOrientationScore,
    Orientation,
    PageItem,
    Size,
)
from docling_core.types.doc.common.constants import CURRENT_VERSION, SCHEMA_VERSION_HISTORY

pytestmark = pytest.mark.xfail(strict=True, reason="OCR orientation record not implemented yet")


def _turned_decision() -> OcrOrientationDecision:
    """A region OSD reported as upside down, read both ways, turned reading won."""
    return OcrOrientationDecision(
        engine="tesserocr",
        region=BoundingBox(l=0, t=0, r=612, b=792),
        reported_angle=Orientation.ROT_180,
        reported_confidence=4.7,
        scores=[
            OcrOrientationScore(angle=Orientation.ROT_0, score=210.0),
            OcrOrientationScore(angle=Orientation.ROT_180, score=930.5),
        ],
        applied_angle=Orientation.ROT_180,
    )


def test_page_has_no_record_by_default():
    """Documents converted without the record are unchanged, in memory and in JSON."""
    page = PageItem(page_no=1, size=Size(width=612, height=792))
    assert page.ocr_orientation is None

    doc = DoclingDocument(name="doc")
    doc.add_page(page_no=1, size=Size(width=612, height=792))
    assert "ocr_orientation" not in doc.export_to_dict()["pages"]["1"]


def test_decision_for_upright_region_read_once():
    """OSD said upright: one reading, nothing to compare, nothing applied."""
    decision = OcrOrientationDecision(
        engine="tesseract",
        region=BoundingBox(l=10, t=20, r=300, b=400),
        reported_angle=Orientation.ROT_0,
        reported_confidence=12.3,
        applied_angle=Orientation.ROT_0,
    )
    assert decision.scores == []


def test_decision_when_orientation_detection_failed():
    """OSD can fail (too little text); the record says so with nulls."""
    decision = OcrOrientationDecision(
        engine="tesserocr",
        region=BoundingBox(l=0, t=0, r=50, b=50),
        reported_angle=None,
        reported_confidence=None,
        applied_angle=Orientation.ROT_0,
    )
    assert decision.reported_angle is None
    assert decision.reported_confidence is None


def test_decision_rejects_an_angle_that_is_not_a_right_angle():
    with pytest.raises(ValidationError):
        OcrOrientationDecision(
            engine="tesserocr",
            region=BoundingBox(l=0, t=0, r=1, b=1),
            reported_angle=45,
            reported_confidence=1.0,
            applied_angle=Orientation.ROT_0,
        )


def test_record_round_trips_through_json():
    doc = DoclingDocument(name="doc")
    page = doc.add_page(page_no=1, size=Size(width=612, height=792))
    page.ocr_orientation = [_turned_decision()]

    restored = DoclingDocument.model_validate_json(doc.model_dump_json())

    assert restored.pages[1].ocr_orientation == [_turned_decision()]
    exported = doc.export_to_dict()["pages"]["1"]["ocr_orientation"][0]
    assert exported["reported_angle"] == "rot_180"
    assert exported["applied_angle"] == "rot_180"
    assert [s["angle"] for s in exported["scores"]] == ["rot_0", "rot_180"]


def test_schema_version_is_1_14():
    assert CURRENT_VERSION == "1.14.0"
    assert SCHEMA_VERSION_HISTORY[-1]["schema"] == "1.14.0"
