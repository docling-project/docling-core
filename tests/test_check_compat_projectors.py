"""Tests for the breaking-change detector in ``scripts/check_compat_projectors.py``."""

import importlib.util
from pathlib import Path

import pytest


def _breaking_changes(old: dict, new: dict) -> list[str]:
    """Call ``_breaking_changes`` from the check script (``scripts/`` is not a package)."""
    path = Path(__file__).parent.parent / "scripts" / "check_compat_projectors.py"
    spec = importlib.util.spec_from_file_location("_check_compat_projectors", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._breaking_changes(old, new)


def _schema(defs: dict) -> dict:
    return {"$defs": defs, "properties": {"pages": {"additionalProperties": {"$ref": "#/$defs/Page"}}}}


_ANGLE = {"enum": ["rot_0", "rot_90"], "type": "string"}
_PAGE = {"properties": {"page_no": {"type": "integer"}}, "required": ["page_no"]}


@pytest.mark.xfail(strict=True, reason="unions inside a new model are reported as breaking")
def test_union_inside_a_new_model_on_a_lenient_model_is_not_breaking():
    """An old client ignores the new key, so it never sees the new model or its unions."""
    old = _schema({"Angle": _ANGLE, "Page": _PAGE})
    record = {
        "properties": {"angle": {"anyOf": [{"$ref": "#/$defs/Angle"}, {"type": "null"}]}},
        "required": ["angle"],
    }
    page = {
        "properties": {
            **_PAGE["properties"],
            "record": {"anyOf": [{"$ref": "#/$defs/Record"}, {"type": "null"}], "default": None},
        },
        "required": ["page_no"],
    }
    new = _schema({"Angle": _ANGLE, "Page": page, "Record": record})

    assert _breaking_changes(old, new) == []


def test_new_branch_in_an_existing_union_is_breaking():
    union = {"anyOf": [{"$ref": "#/$defs/Angle"}, {"type": "null"}]}
    old = _schema({"Angle": _ANGLE, "Page": {"properties": {"angle": union}}})
    widened = {"anyOf": [{"$ref": "#/$defs/Angle"}, {"$ref": "#/$defs/Other"}, {"type": "null"}]}
    new = _schema({"Angle": _ANGLE, "Other": _ANGLE, "Page": {"properties": {"angle": widened}}})

    assert any("New subtype(s) in union" in f for f in _breaking_changes(old, new))


def test_existing_field_turned_into_a_union_with_a_new_model_is_breaking():
    old = _schema({"Angle": _ANGLE, "Page": {"properties": {"angle": {"$ref": "#/$defs/Angle"}}}})
    union = {"anyOf": [{"$ref": "#/$defs/Angle"}, {"$ref": "#/$defs/Other"}]}
    new = _schema({"Angle": _ANGLE, "Other": _ANGLE, "Page": {"properties": {"angle": union}}})

    assert any("New subtype(s) in union" in f for f in _breaking_changes(old, new))
