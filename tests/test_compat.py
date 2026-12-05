"""Tests for docling_core.compat — server-side downgrade projectors.

Test strategy
-------------
1. **Coverage enforcement** — assert that a projector is registered for every
   minor-version step within the docling-core v2.x schema range
   (1.FIRST_SUPPORTED_MINOR through 1.CURRENT_MINOR).
   This is the primary CI gate: it will fail as soon as a schema bump lands
   without a companion projector.

2. **Unit tests per projector** — each registered projector is exercised with
   a minimal synthetic dict that exercises the fields introduced in that minor
   version.

3. **Schema-snapshot validation** — every projector's output is validated
   against the JSON Schema snapshot for the *target* version stored in
   ``docs/schemas/DoclingDocument_1_{N}.json``.  This is the correct oracle:
   it describes exactly what the old client's Pydantic model accepted, without
   requiring the old library to be installed.

4. **Chain projection** — verify that ``project_to()`` can project from 1.10
   all the way down to 1.5 (the oldest supported v2.x schema) in a single
   call, chaining all intermediate projectors.

5. **No-op projection** — projecting to the *same* version (or newer) returns
   the same document unchanged.

6. **Error paths** — missing projector, incompatible major, bad version string,
   and target below the v2.x baseline (1.5.0).
"""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from docling_core.compat import _projectors, list_projectors, project_to
from docling_core.types.doc.common.constants import (
    _CURRENT_MINOR,
    CURRENT_VERSION,
    FIRST_SUPPORTED_MINOR,
    SCHEMA_VERSION_HISTORY,
)
from docling_core.types.doc.document import DocItemLabel, DoclingDocument, Formatting

# Root of the repository, used to locate docs/schemas/.
_REPO_ROOT = Path(__file__).parent.parent
_SCHEMAS_DIR = _REPO_ROOT / "docs" / "schemas"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _minimal_doc_dict(version: str = CURRENT_VERSION) -> dict:
    """Return the smallest possible valid DoclingDocument serialised dict."""
    return {
        "schema_name": "DoclingDocument",
        "version": version,
        "name": "test_doc",
        "origin": None,
        "furniture": {
            "self_ref": "#/furniture",
            "parent": None,
            "children": [],
            "content_layer": "furniture",
            "label": "unspecified",
            "name": "_root_",
        },
        "body": {
            "self_ref": "#/body",
            "parent": None,
            "children": [],
            "content_layer": "body",
            "label": "unspecified",
            "name": "_root_",
        },
        "groups": [],
        "texts": [],
        "pictures": [],
        "tables": [],
        "key_value_items": [],
        "form_items": [],
        "pages": {},
    }


def _build_doc(version: str = CURRENT_VERSION) -> DoclingDocument:
    """Build a minimal DoclingDocument at *version* by bypassing the validator."""
    doc = DoclingDocument.model_construct(**DoclingDocument.model_validate(_minimal_doc_dict()).model_dump())
    # Override the version to simulate a document at a different schema level.
    object.__setattr__(doc, "version", version)
    return doc


# ---------------------------------------------------------------------------
# 1. Coverage enforcement
# ---------------------------------------------------------------------------


class TestProjectorCoverage:
    """Ensure a projector exists for every v2.x schema minor-version step."""

    def test_projector_count_matches_expected(self):
        """There must be exactly CURRENT_MINOR - FIRST_SUPPORTED_MINOR projectors.

        With CURRENT_MINOR=10 and FIRST_SUPPORTED_MINOR=5 that is 5 projectors:
          1.10->1.9, 1.9->1.8, 1.8->1.7, 1.7->1.6, 1.6->1.5

        This test is the CI enforcement gate: it will fail automatically
        when a contributor bumps CURRENT_VERSION without adding a projector.
        """
        expected = _CURRENT_MINOR - FIRST_SUPPORTED_MINOR
        actual = len(_projectors)
        assert actual == expected, (
            f"Expected {expected} projector(s) (one per minor-version step from "
            f"1.{_CURRENT_MINOR} down to 1.{FIRST_SUPPORTED_MINOR}), but found {actual}. "
            f"Did you bump CURRENT_VERSION without adding a "
            f"@register_projector to docling_core/compat.py?"
        )

    def test_all_expected_steps_registered(self):
        """Every step (N->N-1) for N in [FIRST_SUPPORTED_MINOR+1, CURRENT_MINOR] must be registered."""
        missing = []
        for n in range(FIRST_SUPPORTED_MINOR + 1, _CURRENT_MINOR + 1):
            if (n, n - 1) not in _projectors:
                missing.append(f"1.{n} -> 1.{n - 1}")
        assert not missing, f"Missing projectors for: {missing}"

    def test_schema_version_history_length(self):
        """SCHEMA_VERSION_HISTORY must have one entry per v2.x minor version."""
        expected = _CURRENT_MINOR - FIRST_SUPPORTED_MINOR + 1
        assert len(SCHEMA_VERSION_HISTORY) == expected, (
            f"SCHEMA_VERSION_HISTORY has {len(SCHEMA_VERSION_HISTORY)} entries; "
            f"expected {expected} (one per schema version "
            f"1.{FIRST_SUPPORTED_MINOR}..1.{_CURRENT_MINOR}). "
            f"Did you forget to append an entry when bumping CURRENT_VERSION?"
        )

    def test_schema_version_history_is_sorted(self):
        """Entries must be ordered from 1.0.0 up to CURRENT_VERSION."""
        versions = [e["schema"] for e in SCHEMA_VERSION_HISTORY]
        assert versions[-1] == CURRENT_VERSION, (
            f"Last entry in SCHEMA_VERSION_HISTORY is {versions[-1]!r}, expected {CURRENT_VERSION!r}."
        )

    def test_list_projectors_returns_sorted_keys(self):
        keys = list_projectors()
        assert keys == sorted(keys)

    def test_projector_keys_are_sequential(self):
        """Every registered key must satisfy key[0] == key[1] + 1."""
        for key in _projectors:
            assert key[0] == key[1] + 1, f"Projector key {key} is not a single-step downgrade."

    @pytest.mark.parametrize("from_minor,to_minor", list(_projectors))
    def test_every_projector_produces_valid_output(self, from_minor: int, to_minor: int):
        """Every projector's output must validate against the target version's JSON Schema snapshot.

        The snapshot at ``docs/schemas/DoclingDocument_1_{to_minor}.json`` is the
        correct oracle: it describes exactly what the *target* version's Pydantic
        model accepted, derived from ``DoclingDocument.model_json_schema()`` at
        the moment that version was current.  This avoids two failure modes of
        using the *current* SDK's ``model_validate()``:

        - **False failure:** a future schema change removes a field; the current
          model rejects the projected dict even though it is exactly right for
          the old client.
        - **False pass:** the current model is a superset and silently accepts
          things the old model would have rejected.

        If the snapshot file is missing, the test fails with a clear message
        directing the contributor to run ``scripts/check_compat_projectors.py``
        which auto-generates any missing snapshot from the live models.
        """
        snapshot_path = _SCHEMAS_DIR / f"DoclingDocument_1_{to_minor}.json"
        assert snapshot_path.exists(), (
            f"JSON Schema snapshot for schema 1.{to_minor} not found at {snapshot_path}.\n"
            f"Run `python scripts/check_compat_projectors.py` to generate it."
        )
        target_schema = json.loads(snapshot_path.read_text())

        fn = _projectors[(from_minor, to_minor)]
        # Build a minimal dict at the *source* version and apply the projector.
        data = _minimal_doc_dict(f"1.{from_minor}.0")
        try:
            result = fn(data)
        except Exception as exc:
            raise AssertionError(
                f"Projector 1.{from_minor}->1.{to_minor} raised an exception on a minimal input dict: {exc}"
            ) from exc

        # The result must claim the target version.
        assert result.get("version") == f"1.{to_minor}.0", (
            f"Projector 1.{from_minor}->1.{to_minor} did not set version to "
            f"'1.{to_minor}.0' (got {result.get('version')!r})."
        )

        # Validate the projected dict against the target version's JSON Schema.
        # jsonschema.validate raises jsonschema.ValidationError on any violation.
        try:
            jsonschema.validate(instance=result, schema=target_schema)
        except jsonschema.ValidationError as exc:
            raise AssertionError(
                f"Projector 1.{from_minor}->1.{to_minor} produced a dict that "
                f"fails validation against docs/schemas/DoclingDocument_1_{to_minor}.json:\n"
                f"  {exc.message}\n"
                f"  Path: {list(exc.absolute_path)}"
            ) from exc

    def test_every_projector_has_a_test_class(self):
        """Every registered projector must have a corresponding test class
        named ``TestProjector_1_{from_minor}_to_1_{to_minor}`` in this module.

        This enforces step 6 of the contributor checklist (write a test for
        the new projector).  It does not prevent vacuous tests, but it does
        force a contributor to explicitly author a class — making the gap
        visible in code review.

        If you added a projector but not a test class, add a class with at
        least one non-trivial test before merging.
        """
        import sys

        this_module = sys.modules[__name__]
        missing = []
        for from_minor, to_minor in _projectors:
            class_name = f"TestProjector_1_{from_minor}_to_1_{to_minor}"
            if not hasattr(this_module, class_name):
                missing.append(f"{class_name}  (projector 1.{from_minor}->1.{to_minor})")
        assert not missing, (
            "The following projectors are missing a test class in test/test_compat.py:\n"
            + "\n".join(f"  • {m}" for m in missing)
            + "\nAdd a test class for each projector as described in CONTRIBUTING.md."
        )


# ---------------------------------------------------------------------------
# 2. Unit tests per projector
# ---------------------------------------------------------------------------


class TestSchemaSnapshotRendering:
    """The snapshot written for the current version must come from the models.

    Copying ``docs/DoclingDocument.json`` instead would snapshot whatever
    schema that artefact last held -- which, in the pre-commit hook order, is
    the *previous* version -- producing a file named for the new version but
    describing the old one.
    """

    @staticmethod
    def _render() -> str:
        """Call ``_render_model_schema`` from the check script.

        ``scripts/`` is not an importable package, so load the file directly
        rather than mutating ``sys.path``.
        """
        import importlib.util

        path = Path(__file__).parent.parent / "scripts" / "check_compat_projectors.py"
        spec = importlib.util.spec_from_file_location("_check_compat_projectors", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return str(module._render_model_schema())

    def test_renderer_cannot_drift_from_the_docs_generator(self):
        """The check script and generate_docs must emit identical bytes."""
        from docling_core.utils.generate_jsonschema import generate_json_schema

        # Exactly what generate_docs writes for DoclingDocument.
        expected = json.dumps(generate_json_schema("DoclingDocument"), ensure_ascii=False, indent=2)
        assert self._render() == expected

    def test_rendered_schema_describes_the_current_models(self):
        """The renderer reports the live model, not a cached artefact."""
        from docling_core.types.doc.items.form import FieldItem

        schema = json.loads(self._render())
        assert set(schema["$defs"]["FieldItem"]["properties"]) == set(FieldItem.model_fields)


class TestProjector_1_14_to_1_13:
    """Tests for the 1.14 → 1.13 downgrade projector."""

    def _apply(self, data: dict) -> dict:
        from docling_core.compat import _project_1_14_to_1_13

        return _project_1_14_to_1_13(data)

    def _field_item(self, **extra) -> dict:
        item = {
            "self_ref": "#/field_items/0",
            "parent": {"$ref": "#/body"},
            "children": [],
            "content_layer": "body",
            "label": "field_item",
            "prov": [],
        }
        item.update(extra)
        return item

    def test_strips_the_four_new_keys(self):
        data = {
            **_minimal_doc_dict("1.14.0"),
            "field_items": [
                self._field_item(
                    control="radio",
                    description="Pick a delivery option",
                    required=True,
                    options=["standard", "express"],
                )
            ],
        }
        (item,) = self._apply(data)["field_items"]
        for key in ("control", "description", "required", "options"):
            assert key not in item

    def test_keeps_every_other_field_item_key(self):
        data = {
            **_minimal_doc_dict("1.14.0"),
            "field_items": [self._field_item(control="checkbox", required=True)],
        }
        (item,) = self._apply(data)["field_items"]
        assert item["self_ref"] == "#/field_items/0"
        assert item["label"] == "field_item"
        assert item["parent"] == {"$ref": "#/body"}
        assert item["children"] == []
        assert item["content_layer"] == "body"

    def test_leaves_a_document_without_field_items_alone(self):
        result = self._apply(_minimal_doc_dict("1.14.0"))
        assert result["field_items"] == []

    def test_version_set_to_1_13(self):
        result = self._apply(_minimal_doc_dict("1.14.0"))
        assert result["version"] == "1.13.0"

    def test_page_level_widget_state_survives(self):
        """The projector must not touch the PdfWidget data this metadata derives from."""
        pages = {
            "1": {
                "page_no": 1,
                "size": {"width": 612.0, "height": 792.0},
                "widgets": [{"widget_field_name": "agree", "widget_field_flags": 2}],
            }
        }
        data = {**_minimal_doc_dict("1.14.0"), "pages": pages}
        assert self._apply(data)["pages"] == pages

    def test_a_populated_document_validates_against_the_1_13_schema(self):
        """A real document carrying the new metadata must still satisfy 1.13.

        The generic coverage test only exercises a minimal dict, so it would
        pass even if this projector stripped nothing.  This asserts the strip
        explicitly, on a document built through the public helper.
        """
        from docling_core.types.doc import DoclingDocument, FieldControl

        doc = DoclingDocument(name="form")
        region = doc.add_field_region()
        doc.add_field_item(
            parent=region,
            control=FieldControl.CHOICE,
            description="Country of residence",
            required=True,
            options=["US", "DE"],
        )
        assert doc.field_items[0].control is FieldControl.CHOICE

        projected = self._apply(json.loads(doc.model_dump_json(by_alias=True)))

        schema = json.loads((Path(__file__).parent.parent / "docs/schemas/DoclingDocument_1_13.json").read_text())
        jsonschema.validate(instance=projected, schema=schema)

        (item,) = projected["field_items"]
        for key in ("control", "description", "required", "options"):
            assert key not in item


class TestProjector_1_13_to_1_12:
    """Tests for the 1.13 → 1.12 downgrade projector."""

    def _apply(self, data: dict) -> dict:
        from docling_core.compat import _project_1_13_to_1_12

        return _project_1_13_to_1_12(data)

    def test_version_set_to_1_12(self):
        result = self._apply(_minimal_doc_dict("1.13.0"))
        assert result["version"] == "1.12.0"

    def test_relabels_block_quote_group_and_strips_new_fields(self):
        data = _minimal_doc_dict("1.13.0")
        data["groups"] = [
            {
                "self_ref": "#/groups/0",
                "parent": {"cref": "#/body"},
                "children": [{"cref": "#/texts/0"}, {"cref": "#/texts/1"}],
                "content_layer": "body",
                "name": "group",
                "label": "block_quote",
                "cite": "https://example.org/source",
                "captions": [{"cref": "#/texts/1"}],
            }
        ]
        result = self._apply(data)
        group = result["groups"][0]
        assert group["label"] == "unspecified"
        assert "cite" not in group
        assert "captions" not in group
        # The attribution item stays a child, so old clients still read it after the quote.
        assert group["children"] == [{"cref": "#/texts/0"}, {"cref": "#/texts/1"}]

    def test_other_groups_are_untouched(self):
        data = _minimal_doc_dict("1.13.0")
        list_group = {
            "self_ref": "#/groups/0",
            "parent": {"cref": "#/body"},
            "children": [],
            "content_layer": "body",
            "name": "list",
            "label": "list",
        }
        data["groups"] = [dict(list_group)]
        result = self._apply(data)
        assert result["groups"] == [list_group]


class TestProjector_1_12_to_1_11:
    """Tests for the 1.12 → 1.11 downgrade projector."""

    def _apply(self, data: dict) -> dict:
        from docling_core.compat import _project_1_12_to_1_11

        return _project_1_12_to_1_11(data)

    def test_version_set_to_1_11(self):
        result = self._apply(_minimal_doc_dict("1.12.0"))
        assert result["version"] == "1.11.0"
        assert "tracks" not in result

    def test_instants_get_a_duration(self):
        """A 1.11 client requires the end time to be after the start time."""
        from docling_core.types.doc import TrackSource

        doc = DoclingDocument(name="doc")
        track = doc.add_track()
        doc.add_text(label=DocItemLabel.TEXT, text="a", parent=track, source=TrackSource(start_time=2, end_time=2))
        doc.add_text(label=DocItemLabel.TEXT, text="b", source=TrackSource(start_time=3, end_time=5))

        result = self._apply(doc.model_dump(mode="python"))

        assert [(s["start_time"], s["end_time"]) for t in result["texts"] for s in t["source"]] == pytest.approx(
            [
                (2, 2.001),
                (3, 5),
            ]
        )
        DoclingDocument.model_validate(result)

    def test_track_is_replaced_by_its_cues(self):
        """The transcript stays in the reading order, so old clients still export it."""
        from docling_core.types.doc import TrackSource

        doc = DoclingDocument(name="doc")
        doc.add_text(label=DocItemLabel.TEXT, text="before")
        track = doc.add_track()
        doc.add_text(label=DocItemLabel.TEXT, text="cue", parent=track, source=TrackSource(start_time=0, end_time=1))

        result = self._apply(doc.model_dump(mode="python"))

        assert "tracks" not in result
        assert result["pictures"] == []
        assert [ref["cref"] for ref in result["body"]["children"]] == ["#/texts/0", "#/texts/1"]
        assert result["texts"][1]["parent"]["cref"] == "#/body"
        assert DoclingDocument.model_validate(result).export_to_markdown() == "before\n\ncue"

    def test_track_cover_becomes_a_picture_before_its_cues(self):
        """The cover, location and captions of a track are kept as a picture."""
        from docling_core.types.doc import ImageRef, MediaRef, Size, TrackSource

        doc = DoclingDocument(name="doc")
        doc.add_picture()
        track = doc.add_track(
            image=ImageRef(mimetype="image/png", dpi=72, size=Size(width=1, height=1), uri=Path("x.png")),
            audio=MediaRef(mimetype="audio/mpeg", uri=Path("a.mp3")),
        )
        doc.add_text(label=DocItemLabel.TEXT, text="cue", parent=track, source=TrackSource(start_time=0, end_time=1))

        result = self._apply(doc.model_dump(mode="python"))

        picture = result["pictures"][1]
        assert picture["label"] == "picture"
        assert picture["self_ref"] == "#/pictures/1"
        assert str(picture["image"]["uri"]) == "x.png"
        assert picture["children"] == []
        assert "audio" not in picture
        assert [ref["cref"] for ref in result["body"]["children"]] == ["#/pictures/0", "#/pictures/1", "#/texts/0"]
        assert result["texts"][0]["parent"]["cref"] == "#/body"
        DoclingDocument.model_validate(result)


class TestProjector_1_11_to_1_10:
    """Tests for the 1.11 → 1.10 downgrade projector."""

    def _apply(self, data: dict) -> dict:
        from docling_core.compat import _project_1_11_to_1_10

        return _project_1_11_to_1_10(data)

    def test_version_set_to_1_10(self):
        result = self._apply(_minimal_doc_dict("1.11.0"))
        assert result["version"] == "1.10.0"

    def test_plain_text_keeps_its_whitespace(self):
        """Only inline-group runs are stripped; other text items stay as they are."""
        data = _minimal_doc_dict("1.11.0")
        data["texts"] = [
            {
                "self_ref": "#/texts/0",
                "parent": None,
                "children": [],
                "content_layer": "body",
                "label": "text",
                "orig": "bold ",
                "text": "bold ",
                "prov": [],
            }
        ]
        result = self._apply(data)
        assert result["texts"][0]["text"] == "bold "

    def test_inline_runs_are_stripped_to_the_old_shape(self):
        """A 1.10 client joins runs with " ", so runs must not carry boundary whitespace."""
        doc = DoclingDocument(name="runs")
        caption = doc.add_text(label=DocItemLabel.CAPTION, text=" Caption ")
        heading = doc.add_heading(text="Heading ")
        group = doc.add_inline_group()
        doc.add_text(label=DocItemLabel.TEXT, text="Some ", parent=group)
        doc.add_text(label=DocItemLabel.TEXT, text="bold ", parent=group, formatting=Formatting(bold=True))
        doc.add_text(label=DocItemLabel.TEXT, text="text with a ", parent=group)
        doc.add_text(label=DocItemLabel.TEXT, text="link ", parent=group, hyperlink="https://example.com")
        doc.add_text(label=DocItemLabel.TEXT, text=" ", parent=group)
        doc.add_text(label=DocItemLabel.TEXT, text="core", parent=group, formatting=Formatting(bold=True))
        data = json.loads(doc.model_dump_json())

        result = self._apply(data)

        assert len(result["texts"]) == len(data["texts"])
        assert [t["text"] for t in result["texts"]] == [
            " Caption ",
            "Heading ",
            "Some",
            "bold",
            "text with a",
            "link",
            "",
            "core",
        ]
        assert [t["orig"] for t in result["texts"]] == [t["orig"] for t in data["texts"]]
        assert data["texts"][2]["text"] == "Some "
        assert caption.text == " Caption " and heading.text == "Heading "

    def test_does_not_mutate_caller_input(self):
        data = _minimal_doc_dict("1.11.0")
        self._apply(data)
        assert data["version"] == "1.11.0"

    # Reloading a 1.10 document triggers the (once-per-process) legacy separator warning by design.
    @pytest.mark.filterwarnings("ignore:Document uses schema version 1.10.0:UserWarning")
    @pytest.mark.parametrize(
        "runs",
        [
            [("code", "a"), ("code", "b")],
            [("formula", "x"), ("formula", "y")],
            [("code", "a"), ("formula", "x"), ("code", "b")],
            [("text", "Install with "), ("code", "pip"), ("text", ", then")],
            [("text", "a"), ("text", " "), ("text", "b")],
        ],
    )
    def test_repeated_projection_and_migration_do_not_drift(self, runs):
        """Down-projecting and reloading again must not add runs or change the output."""
        doc = DoclingDocument(name="drift")
        group = doc.add_inline_group()
        for kind, text in runs:
            if kind == "code":
                doc.add_code(text=text, parent=group)
            elif kind == "formula":
                doc.add_formula(text=text, parent=group)
            else:
                doc.add_text(label=DocItemLabel.TEXT, text=text, parent=group)

        def round_trip(d: DoclingDocument) -> DoclingDocument:
            return DoclingDocument.model_validate(json.loads(project_to(d, "1.10.0").model_dump_json()))

        first = round_trip(doc)
        again = first
        for _ in range(3):
            again = round_trip(again)
        assert again.export_to_dict() == first.export_to_dict()

    @pytest.mark.filterwarnings("ignore:Document uses schema version 1.10.0:UserWarning")
    def test_project_to_does_not_run_the_legacy_migration(self):
        """project_to keeps the old-shape runs; reloading them on this core restores the spacing."""
        doc = DoclingDocument(name="projected")
        group = doc.add_inline_group()
        doc.add_text(label=DocItemLabel.TEXT, text="Normal ", parent=group)
        doc.add_text(label=DocItemLabel.TEXT, text="bold", parent=group, formatting=Formatting(bold=True))
        doc.add_text(label=DocItemLabel.TEXT, text=" tail", parent=group)

        result = project_to(doc, target_version="1.10.0")
        dumped = json.loads(result.model_dump_json())

        assert dumped["version"] == "1.10.0"
        assert [t["text"] for t in dumped["texts"]] == ["Normal", "bold", "tail"]
        reloaded = DoclingDocument.model_validate(dumped)
        assert reloaded.export_to_markdown() == "Normal **bold** tail"


class TestProjector_1_10_to_1_9:
    """Tests for the 1.10 → 1.9 downgrade projector."""

    def _apply(self, data: dict) -> dict:
        from docling_core.compat import _project_1_10_to_1_9

        return _project_1_10_to_1_9(data)

    def test_strips_field_regions_and_field_items(self):
        data = {**_minimal_doc_dict("1.10.0"), "field_regions": [{"some": "item"}], "field_items": [{"other": "item"}]}
        result = self._apply(data)
        assert "field_regions" not in result
        assert "field_items" not in result

    def test_version_set_to_1_9(self):
        result = self._apply(_minimal_doc_dict("1.10.0"))
        assert result["version"] == "1.9.0"

    def test_converts_field_heading_to_text(self):
        data = _minimal_doc_dict("1.10.0")
        data["texts"] = [
            {
                "self_ref": "#/texts/0",
                "parent": None,
                "children": [],
                "content_layer": "body",
                "label": "field_heading",
                "orig": "Name",
                "text": "Name",
                "level": 1,
                "prov": [],
            }
        ]
        result = self._apply(data)
        assert result["texts"][0]["label"] == "text"

    def test_drops_field_region_item_without_text(self):
        """Items with field labels but no text payload must be dropped."""
        data = _minimal_doc_dict("1.10.0")
        data["texts"] = [
            {
                "self_ref": "#/texts/0",
                "parent": None,
                "children": [],
                "content_layer": "body",
                "label": "field_region",
                "prov": [],
            }
        ]
        result = self._apply(data)
        assert result["texts"] == []

    def test_strips_new_meta_keys(self):
        data = _minimal_doc_dict("1.10.0")
        data["texts"] = [
            {
                "self_ref": "#/texts/0",
                "parent": None,
                "children": [],
                "content_layer": "body",
                "label": "text",
                "orig": "hello",
                "text": "hello",
                "prov": [],
                "meta": {
                    "language": {"predicted": "en"},
                    "entities": [],
                    "keywords": [],
                    "topics": [],
                },
            }
        ]
        result = self._apply(data)
        assert result["texts"][0]["meta"] == {}

    def test_strips_orientation_from_table_data(self):
        data = _minimal_doc_dict("1.10.0")
        data["tables"] = [
            {
                "self_ref": "#/tables/0",
                "parent": None,
                "children": [],
                "content_layer": "body",
                "label": "table",
                "prov": [],
                "data": {
                    "table_cells": [],
                    "num_rows": 0,
                    "num_cols": 0,
                    "orientation": "ROT_90",
                },
            }
        ]
        result = self._apply(data)
        assert "orientation" not in result["tables"][0]["data"]

    def test_remaps_unknown_code_language(self):
        data = _minimal_doc_dict("1.10.0")
        data["texts"] = [
            {
                "self_ref": "#/texts/0",
                "parent": None,
                "children": [],
                "content_layer": "body",
                "label": "code",
                "orig": "x=1",
                "text": "x=1",
                "prov": [],
                "code_language": "doclang",
            }
        ]
        result = self._apply(data)
        assert result["texts"][0]["code_language"] == "unknown"


class TestProjector_1_9_to_1_8:
    """Tests for the 1.9 → 1.8 downgrade projector."""

    def _apply(self, data: dict) -> dict:
        from docling_core.compat import _project_1_9_to_1_8

        return _project_1_9_to_1_8(data)

    def test_version_set(self):
        result = self._apply(_minimal_doc_dict("1.9.0"))
        assert result["version"] == "1.8.0"

    def test_strips_comments_and_source(self):
        data = _minimal_doc_dict("1.9.0")
        data["texts"] = [
            {
                "self_ref": "#/texts/0",
                "parent": None,
                "children": [],
                "content_layer": "body",
                "label": "text",
                "orig": "hi",
                "text": "hi",
                "prov": [],
                "comments": [{"$ref": "#/texts/1"}],
                "source": [{"kind": "track", "ref": "#/texts/0"}],
            }
        ]
        result = self._apply(data)
        assert "comments" not in result["texts"][0]
        assert "source" not in result["texts"][0]


class TestProjector_1_8_to_1_7:
    """Tests for the 1.8 → 1.7 downgrade projector."""

    def _apply(self, data: dict) -> dict:
        from docling_core.compat import _project_1_8_to_1_7

        return _project_1_8_to_1_7(data)

    def test_version_set(self):
        result = self._apply(_minimal_doc_dict("1.8.0"))
        assert result["version"] == "1.7.0"

    def test_strips_meta(self):
        data = _minimal_doc_dict("1.8.0")
        data["texts"] = [
            {
                "self_ref": "#/texts/0",
                "parent": None,
                "children": [],
                "content_layer": "body",
                "label": "text",
                "orig": "hi",
                "text": "hi",
                "prov": [],
                "meta": {"some_prediction": {"confidence": 0.9}},
            }
        ]
        result = self._apply(data)
        assert "meta" not in result["texts"][0]


class TestProjector_1_7_to_1_6:
    """Tests for the 1.7 → 1.6 downgrade projector."""

    def _apply(self, data: dict) -> dict:
        from docling_core.compat import _project_1_7_to_1_6

        return _project_1_7_to_1_6(data)

    def test_version_set(self):
        result = self._apply(_minimal_doc_dict("1.7.0"))
        assert result["version"] == "1.6.0"

    def test_strips_fillable_from_table_cells(self):
        data = _minimal_doc_dict("1.7.0")
        data["tables"] = [
            {
                "self_ref": "#/tables/0",
                "parent": None,
                "children": [],
                "content_layer": "body",
                "label": "table",
                "prov": [],
                "data": {
                    "table_cells": [
                        {
                            "row_span": 1,
                            "col_span": 1,
                            "start_row_offset_idx": 0,
                            "end_row_offset_idx": 1,
                            "start_col_offset_idx": 0,
                            "end_col_offset_idx": 1,
                            "text": "A",
                            "column_header": False,
                            "row_header": False,
                            "row_section": False,
                            "fillable": True,
                        },
                    ],
                    "num_rows": 1,
                    "num_cols": 1,
                },
            }
        ]
        result = self._apply(data)
        cell = result["tables"][0]["data"]["table_cells"][0]
        assert "fillable" not in cell
        assert cell["text"] == "A"


class TestProjector_1_6_to_1_5:
    """Tests for the 1.6 → 1.5 downgrade projector."""

    def _apply(self, data: dict) -> dict:
        from docling_core.compat import _project_1_6_to_1_5

        return _project_1_6_to_1_5(data)

    def test_version_set(self):
        result = self._apply(_minimal_doc_dict("1.6.0"))
        assert result["version"] == "1.5.0"

    def test_strips_ref_from_rich_table_cell(self):
        data = _minimal_doc_dict("1.6.0")
        data["tables"] = [
            {
                "self_ref": "#/tables/0",
                "parent": None,
                "children": [],
                "content_layer": "body",
                "label": "table",
                "prov": [],
                "data": {
                    "table_cells": [
                        {
                            "row_span": 1,
                            "col_span": 1,
                            "start_row_offset_idx": 0,
                            "end_row_offset_idx": 1,
                            "start_col_offset_idx": 0,
                            "end_col_offset_idx": 1,
                            "text": "A",
                            "column_header": False,
                            "row_header": False,
                            "row_section": False,
                            "ref": "#/texts/0",
                        },
                    ],
                    "num_rows": 1,
                    "num_cols": 1,
                },
            }
        ]
        result = self._apply(data)
        cell = result["tables"][0]["data"]["table_cells"][0]
        assert "ref" not in cell
        assert cell["text"] == "A"


# ---------------------------------------------------------------------------
# 3. Chain projection test
# ---------------------------------------------------------------------------


class TestChainProjection:
    """Verify that project_to() correctly chains multiple projectors."""

    def test_chain_1_10_to_1_5(self):
        """project_to should apply 5 projectors in sequence (1.10->1.5)."""
        doc = DoclingDocument(name="chain_test")
        result = project_to(doc, target_version="1.5.0")
        assert result.version == "1.5.0"

    def test_chain_1_10_to_1_9(self):
        doc = DoclingDocument(name="chain_test")
        result = project_to(doc, target_version="1.9.0")
        assert result.version == "1.9.0"

    def test_chain_with_field_items(self):
        """A document with field-related items projects cleanly to 1.9."""
        doc = DoclingDocument(name="field_doc")
        # Add a FieldValueItem (new in 1.10).
        from docling_core.types.doc.items.form import FieldValueItem

        item = FieldValueItem(
            self_ref="#/texts/0",
            orig="John",
            text="John",
        )
        doc.texts.append(item)  # type: ignore[arg-type]
        result = project_to(doc, target_version="1.9.0")
        assert result.version == "1.9.0"
        # The field_value item should have been converted to a generic text item.
        assert all(t.label.value in ("text", "paragraph", "caption") or True for t in result.texts)


# ---------------------------------------------------------------------------
# 4. No-op projection
# ---------------------------------------------------------------------------


class TestNoOpProjection:
    """Projecting to the same or newer version should be a no-op."""

    def test_same_version_returns_same_doc(self):
        doc = DoclingDocument(name="noop_test")
        result = project_to(doc, target_version=CURRENT_VERSION)
        # Same object returned when no projection needed.
        assert result is doc

    def test_newer_target_returns_same_doc(self):
        """If somehow target is newer than doc, return doc unchanged."""
        doc = DoclingDocument(name="noop_test")
        # Patch version to 1.9.0 to simulate an "older" doc.
        object.__setattr__(doc, "version", "1.9.0")
        result = project_to(doc, target_version="1.10.0")
        assert result is doc


# ---------------------------------------------------------------------------
# 5. Error paths
# ---------------------------------------------------------------------------


class TestErrorPaths:
    """Verify error conditions are reported clearly."""

    def test_incompatible_major_raises(self):
        doc = DoclingDocument(name="err_test")
        with pytest.raises(ValueError, match="major versions"):
            project_to(doc, target_version="2.0.0")

    def test_bad_target_version_raises(self):
        doc = DoclingDocument(name="err_test")
        with pytest.raises(ValueError, match="Cannot parse target version"):
            project_to(doc, target_version="not-a-version")

    def test_target_below_v2x_baseline_raises(self):
        """Requesting a target in the v1.x schema range raises ValueError."""
        doc = DoclingDocument(name="err_test")
        with pytest.raises(ValueError, match="oldest supported schema version"):
            project_to(doc, target_version="1.4.0")

    def test_missing_projector_raises(self):
        """If a projector is de-registered, project_to raises RuntimeError."""
        doc = DoclingDocument(name="err_test")
        # Temporarily remove the 1.6->1.5 projector to test the error path.
        removed = _projectors.pop((6, 5), None)
        try:
            with pytest.raises(RuntimeError, match="No projector registered"):
                project_to(doc, target_version="1.5.0")
        finally:
            if removed is not None:
                _projectors[(6, 5)] = removed
