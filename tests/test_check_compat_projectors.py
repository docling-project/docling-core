"""Tests for the breaking-change detector in ``scripts/check_compat_projectors.py``."""

import importlib.util
import json
from pathlib import Path


def _breaking_changes(old: dict, new: dict) -> list[str]:
    """Call ``_breaking_changes`` from the check script (``scripts/`` is not a package)."""
    path = Path(__file__).parent.parent / "scripts" / "check_compat_projectors.py"
    spec = importlib.util.spec_from_file_location("_check_compat_projectors", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._breaking_changes(old, new)


_SCHEMAS = Path(__file__).parent.parent / "docs" / "schemas"


def test_1_11_to_1_12_passes_because_its_break_is_not_in_the_schema():
    """Pinned: the check reports nothing for 1.11 -> 1.12, and that is not a weakening.

    Before unions inside new models were skipped, this step was reported only
    through unions inside the new ``TrackItem``.  Its real break -- body items
    referring into the new top-level ``tracks`` list -- was never visible in the
    schema: ``DoclingDocument`` ignores unknown keys, so the schema alone allows
    an old client to read the document.  The bump to 1.12 was the contributor's
    announcement of that semantic break, as the check's docstring requires.
    """
    old = json.loads((_SCHEMAS / "DoclingDocument_1_11.json").read_text())
    new = json.loads((_SCHEMAS / "DoclingDocument_1_12.json").read_text())

    assert _breaking_changes(old, new) == []


def _schema(defs: dict) -> dict:
    return {"$defs": defs, "properties": {"pages": {"additionalProperties": {"$ref": "#/$defs/Page"}}}}


_ANGLE = {"enum": ["rot_0", "rot_90"], "type": "string"}
_PAGE = {"properties": {"page_no": {"type": "integer"}}, "required": ["page_no"]}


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
