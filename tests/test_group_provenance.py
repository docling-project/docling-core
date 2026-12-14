"""Optional group geometry: owned by the group, with page membership for its unlocated parts."""

import warnings

import pytest
from pydantic import ValidationError

from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.transforms.serializer.doclang import DocLangDocSerializer
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    GroupItem,
    GroupLabel,
    InlineGroup,
    ListGroup,
    ProvenanceItem,
    Size,
    TextItem,
)
from tests.doclang_validation import assert_valid_dclg_xml


def _prov(page_no: int = 1, bbox: tuple[float, float, float, float] = (10, 20, 80, 90)) -> ProvenanceItem:
    return ProvenanceItem(
        page_no=page_no,
        bbox=BoundingBox.from_tuple(bbox, origin=CoordOrigin.TOPLEFT),
        charspan=(0, 0),
    )


def _doc(*page_nos: int) -> DoclingDocument:
    doc = DoclingDocument(name="group provenance")
    for page_no in page_nos:
        doc.add_page(page_no=page_no, size=Size(width=100, height=100))
    return doc


@pytest.mark.parametrize(
    "method,label,group_type",
    [
        ("add_group", None, GroupItem),
        ("add_list_group", None, ListGroup),
        ("add_ordered_list", None, ListGroup),
        ("add_unordered_list", None, ListGroup),
        ("add_group", GroupLabel.LIST, ListGroup),
        ("add_group", GroupLabel.ORDERED_LIST, ListGroup),
    ],
)
def test_group_creation_with_optional_provenance(method: str, label: GroupLabel | None, group_type: type[GroupItem]):
    doc = _doc(1)
    kwargs = {"label": label} if label is not None else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        unlocated = getattr(doc, method)(**kwargs)
        located = getattr(doc, method)(**kwargs, prov=_prov())

    assert type(located) is group_type
    assert located.prov == [_prov()]
    assert unlocated.prov == []
    assert "prov" not in unlocated.model_dump()
    assert located.parent == doc.body.get_ref()
    assert located.get_ref() in doc.body.children


def test_inline_group_rejects_a_location():
    # DocLang writes a located inline group like a located text item that holds it: only the latter reads back.
    doc = _doc(1)
    with pytest.raises(ValueError, match="inline group has no location"):
        doc.add_group(label=GroupLabel.INLINE, prov=_prov())

    runs = doc.add_inline_group()
    doc.add_text(label=DocItemLabel.TEXT, text="run", parent=runs)
    data = doc.model_dump(mode="json", by_alias=True)
    data["groups"][0]["prov"] = [_prov().model_dump(mode="json")]
    with pytest.raises(ValidationError, match="inline group has no location"):
        DoclingDocument.model_validate(data)


def test_doclang_located_inline_group_loads_without_its_location():
    doclang = (
        '<doclang version="0.11"><group><label value="inline"/>'
        '<location value="10"/><location value="10"/><location value="90"/><location value="40"/>'
        "<text>run a</text><text>run b</text></group></doclang>"
    )
    doc = DocLangDocDeserializer().deserialize_str(doclang)
    assert [(type(group), group.prov) for group in doc.groups] == [(InlineGroup, [])]
    assert DoclingDocument.model_validate_json(doc.model_dump_json()) == doc


def test_group_provenance_roundtrip_and_ownership():
    doc = _doc(1, 2)
    group = doc.add_group(prov=_prov())
    nested = doc.add_list_group(parent=group, prov=_prov(2))
    child = doc.add_list_item(text="Unlocated", parent=nested)
    group.prov.append(_prov(2))

    loaded = DoclingDocument.model_validate_json(doc.model_dump_json())
    assert loaded == doc
    assert loaded.groups[0].prov == [_prov(), _prov(2)]
    assert loaded.groups[1].prov == [_prov(2)]
    assert child.prov == loaded.texts[0].prov == []
    assert "prov" not in loaded.body.model_dump()
    assert loaded.texts[0].model_dump()["prov"] == []

    legacy_data = doc.model_dump(mode="json")
    legacy_data["version"] = "1.10.0"
    for item in legacy_data["groups"]:
        item.pop("prov")
    assert all(not item.prov for item in DoclingDocument.model_validate(legacy_data).groups)


@pytest.mark.parametrize("owner", ["body", "group", "list_group"])
def test_document_validation_clamps_group_provenance(owner: str):
    doc = _doc(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        group = doc.body if owner == "body" else getattr(doc, f"add_{owner}")()
    prov = _prov()
    prov.bbox.l = -5
    group.prov.append(prov)

    with pytest.warns(UserWarning, match="coordinate l on page 1 is outside page bounds"):
        validated = DoclingDocument.model_validate(doc.model_dump())
    assert group.get_ref().resolve(validated).prov[0].bbox.l == 0


def test_filter_trims_group_geometry_and_keeps_unlocated_parts_on_group_pages():
    doc = _doc(1, 2, 3)
    doc.body.prov = [_prov(), _prov(2)]
    group = doc.add_group(prov=_prov())
    group.prov.append(_prov(3))
    doc.add_text(label=DocItemLabel.TEXT, text="Page two", parent=group, prov=_prov(2))
    doc.add_text(label=DocItemLabel.TEXT, text="Unlocated", parent=group)

    page_one = doc.filter(page_nrs={1})
    assert page_one.groups[0].prov == [_prov()]
    assert [item.text for item in page_one.texts] == ["Unlocated"]
    assert page_one.texts[0].parent == page_one.groups[0].get_ref()

    page_two = doc.filter(page_nrs={2})
    assert page_two.body.prov == [_prov(2)]
    assert page_two.groups[0].prov == []
    assert [item.text for item in page_two.texts] == ["Page two"]
    assert page_two.texts[0].parent == page_two.groups[0].get_ref()
    assert set(page_two.pages) == {2}
    page_two.validate_document()

    assert group.prov == [_prov(), _prov(3)]
    assert doc.body.prov == [_prov(), _prov(2)]


def test_concatenate_offsets_group_and_root_provenance_without_mutating_sources():
    doc = _doc(5, 6)
    doc.body.prov = [_prov(5), _prov(6)]
    group = doc.add_group(prov=_prov(5))
    doc.add_list_group(parent=group, prov=_prov(6))
    doc.add_text(label=DocItemLabel.TEXT, text="Unlocated", parent=group)

    merged = DoclingDocument.concatenate([doc, doc])
    assert [prov.page_no for prov in merged.body.prov] == [1, 2, 3, 4]
    assert [item.prov[0].page_no for item in merged.groups] == [1, 2, 3, 4]
    assert all(item.prov == [] for item in merged.texts)
    assert set(merged.pages) == {1, 2, 3, 4}
    merged.validate_document()
    assert DoclingDocument.model_validate_json(merged.model_dump_json()) == merged
    assert [prov.page_no for prov in doc.body.prov] == [5, 6]
    assert [item.prov[0].page_no for item in doc.groups] == [5, 6]


def test_located_group_puts_its_unlocated_parts_on_its_page():
    doc = _doc(1, 2)
    doc.add_text(label=DocItemLabel.TEXT, text="Before", prov=_prov(1))
    group = doc.add_group(name="layout_block")
    doc.add_heading(text="Heading", parent=group)
    doc.add_text(label=DocItemLabel.TEXT, text="Paragraph one", parent=group)
    doc.add_text(label=DocItemLabel.TEXT, text="Paragraph two", parent=group)
    doc.add_code(text="print('hello')", parent=group)
    markdown = doc.export_to_markdown()
    chunks = list(HierarchicalChunker().chunk(doc))
    assert doc.export_to_markdown(page_no=2) == ""

    group.prov.append(_prov(2))
    assert doc.export_to_markdown() == markdown
    assert list(HierarchicalChunker().chunk(doc)) == chunks
    assert doc.export_to_markdown(page_no=1) == "Before"
    assert doc.export_to_markdown(page_no=2) == markdown.removeprefix("Before\n\n")
    assert [item.text for item in doc.filter(page_nrs={2}).texts] == [
        "Heading",
        "Paragraph one",
        "Paragraph two",
        "print('hello')",
    ]
    assert [item.text for item, _ in doc.iterate_items(page_no=2) if isinstance(item, TextItem)] == [
        "Heading",
        "Paragraph one",
        "Paragraph two",
        "print('hello')",
    ]


def test_unlocated_part_takes_the_page_of_its_nearest_located_ancestor():
    doc = _doc(1, 2)
    group = doc.add_group(prov=_prov(1))
    group.prov.append(_prov(2))
    items = doc.add_list_group(parent=group)
    item = doc.add_list_item(text="", parent=items, prov=_prov(2))
    runs = doc.add_inline_group(parent=item)
    doc.add_text(label=DocItemLabel.TEXT, text="run", parent=runs)

    assert doc.export_to_markdown(page_no=1) == ""
    assert doc.export_to_markdown(page_no=2) == "- run"
    assert [item.text for item in doc.filter(page_nrs={2}).texts] == ["", "run"]
    assert doc.filter(page_nrs={1}).texts == []


def test_doclang_keeps_group_geometry():
    doc = _doc(1, 2, 3)
    doc.add_text(label=DocItemLabel.TEXT, text="Before", prov=_prov(1))
    items = doc.add_list_group(prov=_prov(1, (5, 50, 60, 100)))
    items.prov.append(_prov(2, (5, 0, 60, 30)))
    doc.add_list_item(text="one", parent=items, prov=_prov(1, (6, 60, 58, 70)))
    doc.add_list_item(text="two", parent=items, prov=_prov(2, (6, 5, 58, 15)))
    group = doc.add_group(label=GroupLabel.SECTION, name="layout_block", prov=_prov(2, (0, 40, 100, 70)))
    doc.add_text(label=DocItemLabel.TEXT, text="Alpha", parent=group)
    doc.add_text(label=DocItemLabel.TEXT, text="Beta", parent=group)
    unlocated_items = doc.add_list_group(prov=_prov(3, (5, 5, 60, 20)))
    doc.add_list_item(text="three", parent=unlocated_items)

    doclang = DocLangDocSerializer(doc=doc).serialize().text
    assert_valid_dclg_xml(doclang)
    loaded = DocLangDocDeserializer().deserialize_str(doclang)
    group_locations = [(item.label, [(p.page_no, p.bbox.as_tuple()) for p in item.prov]) for item in loaded.groups]
    assert group_locations == [
        (GroupLabel.LIST, [(1, (26.0, 256.0, 307.0, 511.0)), (2, (26.0, 0.0, 307.0, 154.0))]),
        (GroupLabel.SECTION, [(2, (0.0, 205.0, 511.0, 358.0))]),
        (GroupLabel.LIST, [(3, (26.0, 26.0, 307.0, 102.0))]),
    ]
    assert [(item.text, item.parent.cref if item.parent else None) for item in loaded.texts] == [
        (item.text, item.parent.cref if item.parent else None) for item in doc.texts
    ]
    assert DocLangDocSerializer(doc=loaded).serialize().text == doclang
