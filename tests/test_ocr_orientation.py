"""Tests for the per-page record of OCR orientation decisions (schema 1.14).

An OCR engine may report that a region of a page is turned, and may read the
region both ways before choosing.  ``PageItem.ocr_orientation`` records, for
each OCR region, what the engine reported, how each reading scored, and which
orientation was applied, so a reviewer can find a wrong choice without
re-running the conversion.

The field is optional on a model that ignores unknown keys, so older
clients read documents carrying it and drop it; no schema bump is needed.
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
        outcome="turned_won",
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
        outcome="read_once",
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
        outcome="read_once",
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
            outcome="read_once",
        )


def _kept_upright(upright_score: float, outcome: str) -> OcrOrientationDecision:
    """A region OSD reported as turned 270 degrees, read both ways, kept as it is."""
    return OcrOrientationDecision(
        engine="tesserocr",
        region=BoundingBox(l=0, t=0, r=612, b=792),
        reported_angle=Orientation.ROT_270,
        reported_confidence=2.1,
        scores=[
            OcrOrientationScore(angle=Orientation.ROT_0, score=upright_score),
            OcrOrientationScore(angle=Orientation.ROT_270, score=400.0),
        ],
        applied_angle=Orientation.ROT_0,
        outcome=outcome,
    )


def test_tie_is_recorded_apart_from_an_upright_win():
    """Both keep the region as it is, for different reasons a corpus run must tell apart."""
    tie = _kept_upright(400.0, "tie")
    upright = _kept_upright(800.0, "upright_won")

    assert tie.applied_angle == upright.applied_angle == Orientation.ROT_0
    assert tie.outcome != upright.outcome
    assert tie.model_dump(mode="json")["outcome"] == "tie"
    assert upright.model_dump(mode="json")["outcome"] == "upright_won"


def test_decision_rejects_an_unknown_outcome():
    with pytest.raises(ValidationError):
        _kept_upright(400.0, "close_enough")


def test_record_round_trips_through_json():
    doc = DoclingDocument(name="doc")
    page = doc.add_page(page_no=1, size=Size(width=612, height=792))
    page.ocr_orientation = [_turned_decision()]

    restored = DoclingDocument.model_validate_json(doc.model_dump_json())

    assert restored.pages[1].ocr_orientation == [_turned_decision()]
    exported = doc.export_to_dict()["pages"]["1"]["ocr_orientation"][0]
    assert exported["reported_angle"] == "rot_180"
    assert exported["applied_angle"] == "rot_180"
    assert exported["outcome"] == "turned_won"
    assert [s["angle"] for s in exported["scores"]] == ["rot_0", "rot_180"]


@pytest.mark.xfail(strict=True, reason="engine_version not implemented yet")
def test_decision_records_the_engine_version():
    """A margin shift after an engine upgrade is attributable only if the version is recorded."""
    decision = _turned_decision().model_copy(update={"engine_version": "5.3.4"})
    restored = OcrOrientationDecision.model_validate_json(decision.model_dump_json())
    assert restored.engine_version == "5.3.4"

    assert _turned_decision().engine_version is None
    assert "engine_version" not in _turned_decision().model_dump(exclude_none=True)
