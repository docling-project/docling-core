"""Tests for page labels, intra-document targets, aside groups and inline quotes (schema 1.14)."""

from pathlib import Path

from docling_core.transforms.serializer.html import HTMLDocSerializer, HTMLParams
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    FineRef,
    Formatting,
    GroupLabel,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)


def _body_html(doc: DoclingDocument, **kwargs) -> str:
    """Return the HTML export between the page wrapper tags."""
    html = doc.export_to_html(**kwargs)
    return html.split("<div class='page'>\n")[1].split("\n</div>\n</body>")[0]


def _doc_with_targets() -> DoclingDocument:
    """A heading, a filler paragraph, a table, and a paragraph that cites the heading and the table."""
    doc = DoclingDocument(name="doc")
    doc.add_heading("Scope")
    doc.add_text(label=DocItemLabel.TEXT, text="Filler.")
    doc.add_table(
        data=TableData(
            num_rows=1,
            num_cols=1,
            table_cells=[
                TableCell(
                    text="42",
                    start_row_offset_idx=0,
                    end_row_offset_idx=1,
                    start_col_offset_idx=0,
                    end_col_offset_idx=1,
                )
            ],
        )
    )
    citing = doc.add_text(label=DocItemLabel.TEXT, text="See Table 3 and Scope.")
    citing.targets = [
        FineRef(cref="#/tables/0", range=(4, 11)),
        FineRef(cref="#/texts/0", range=(16, 21)),
    ]
    return doc


def test_slots_round_trip_and_stay_out_of_documents_without_them():
    doc = _doc_with_targets()
    doc.add_page(page_no=1, size=Size(width=100, height=100)).label = "iv"
    aside = doc.add_group(label=GroupLabel.ASIDE)
    doc.add_text(label=DocItemLabel.TEXT, text="quoted", parent=aside, formatting=Formatting(quote=True))

    dumped = doc.export_to_dict()
    assert dumped["texts"][2]["targets"] == [
        {"$ref": "#/tables/0", "range": [4, 11]},
        {"$ref": "#/texts/0", "range": [16, 21]},
    ]
    assert dumped["pages"]["1"]["label"] == "iv"
    assert dumped["groups"][0]["label"] == "aside"
    assert dumped["texts"][3]["formatting"]["quote"] is True
    assert DoclingDocument.model_validate(dumped).export_to_dict() == dumped

    plain = DoclingDocument(name="doc")
    plain.add_page(page_no=1, size=Size(width=100, height=100))
    plain.add_text(label=DocItemLabel.TEXT, text="bold", formatting=Formatting(bold=True))
    dumped = plain.export_to_dict()
    assert "targets" not in dumped["texts"][0]
    assert "quote" not in dumped["texts"][0]["formatting"]
    assert "label" not in dumped["pages"]["1"]


def test_fragment_only_hyperlink_is_not_rewritten_into_targets():
    """A document written before `targets` keeps its fragment link as it is."""
    doc = DoclingDocument(name="doc")
    doc.add_heading("Scope")
    doc.add_text(label=DocItemLabel.TEXT, text="Section 2", hyperlink=Path("#sec-2"))

    loaded = DoclingDocument.model_validate(doc.export_to_dict())

    assert loaded.texts[1].hyperlink == Path("#sec-2")
    assert loaded.texts[1].targets == []
    assert '<a href="#sec-2">Section 2</a>' in loaded.export_to_html()


def test_delete_items_drops_a_deleted_target_and_renumbers_the_others():
    doc = _doc_with_targets()

    doc.delete_items(node_items=[doc.texts[1]])  # the filler before the citing paragraph
    assert doc.texts[1].targets == [
        FineRef(cref="#/tables/0", range=(4, 11)),
        FineRef(cref="#/texts/0", range=(16, 21)),
    ]

    doc.delete_items(node_items=[doc.texts[0]])  # the cited heading
    assert doc.texts[0].targets == [FineRef(cref="#/tables/0", range=(4, 11))]


def test_repair_of_referenced_orphans_does_not_adopt_a_target():
    """A cited item is not a child of the text that cites it, unlike the caption of a table."""
    doc = DoclingDocument(name="doc")
    citing = doc.add_text(label=DocItemLabel.TEXT, text="See there.")
    cited = doc.add_text(label=DocItemLabel.TEXT, text="There.", parent=citing)
    citing.children = []  # the cited item is now an orphan that names the citing text as its parent
    citing.targets = [FineRef(cref=cited.self_ref)]

    assert doc._repair_referenced_orphans() == 0
    assert citing.children == []


def test_concatenate_renumbers_targets():
    first = DoclingDocument(name="first")
    first.add_text(label=DocItemLabel.TEXT, text="First.")
    second = _doc_with_targets()

    merged = DoclingDocument.concatenate(docs=[first, second])

    citing = merged.texts[3]
    assert citing.text == "See Table 3 and Scope."
    assert citing.targets == [
        FineRef(cref="#/tables/0", range=(4, 11)),
        FineRef(cref="#/texts/1", range=(16, 21)),
    ]
    assert citing.targets[1].resolve(merged).text == "Scope"


def test_filter_drops_a_target_on_a_page_that_is_left_out():
    doc = DoclingDocument(name="doc")
    for page_no in (1, 2):
        doc.add_page(page_no=page_no, size=Size(width=100, height=100))
    bbox = BoundingBox(l=0, t=0, r=10, b=10)
    doc.add_heading("Scope", prov=ProvenanceItem(page_no=1, bbox=bbox, charspan=(0, 5)))
    kept = doc.add_text(
        label=DocItemLabel.TEXT, text="Kept.", prov=ProvenanceItem(page_no=2, bbox=bbox, charspan=(0, 5))
    )
    citing = doc.add_text(
        label=DocItemLabel.TEXT, text="See both.", prov=ProvenanceItem(page_no=2, bbox=bbox, charspan=(0, 9))
    )
    citing.targets = [FineRef(cref="#/texts/0"), FineRef(cref=kept.self_ref)]

    filtered = doc.filter(page_nrs={2})

    assert [t.text for t in filtered.texts] == ["Kept.", "See both."]
    assert filtered.texts[1].targets == [FineRef(cref="#/texts/0")]


def test_extract_items_range_follows_copied_targets_and_drops_the_others():
    doc = _doc_with_targets()

    extracted = doc.extract_items_range(start=doc.tables[0], end=doc.texts[2])

    citing = extracted.texts[0]
    assert citing.text == "See Table 3 and Scope."
    # the table came along, the heading stayed behind
    assert citing.targets == [FineRef(cref="#/tables/0", range=(4, 11))]


def test_html_links_each_target_and_gives_only_targets_an_id():
    doc = _doc_with_targets()

    assert _body_html(doc) == (
        '<h2 id="texts-0">Scope</h2>\n'
        "<p>Filler.</p>\n"
        '<table id="tables-0"><tbody><tr><td>42</td></tr></tbody></table>\n'
        '<p>See <a href="#tables-0">Table 3</a> and <a href="#texts-0">Scope</a>.</p>'
    )


def test_html_whole_run_target_and_caption_id():
    """Without a range the whole run is the link; a caption held by its table still gets the id."""
    doc = DoclingDocument(name="doc")
    caption = doc.add_text(label=DocItemLabel.CAPTION, text="Table 1: totals")
    doc.add_table(data=TableData(num_rows=0, num_cols=0), caption=caption)
    group = doc.add_inline_group()
    doc.add_text(label=DocItemLabel.TEXT, text="See ", parent=group)
    run = doc.add_text(label=DocItemLabel.TEXT, text="Table 1 ", parent=group, formatting=Formatting(bold=True))
    run.targets = [FineRef(cref=caption.self_ref)]
    doc.add_text(label=DocItemLabel.TEXT, text="for totals.", parent=group)

    assert _body_html(doc) == (
        '<table><caption><div class="caption" id="texts-0">Table 1: totals</div></caption></table>\n'
        "<span class='inline-group'>See "
        '<strong><a href="#texts-0">Table 1</a></strong> for totals.</span>'
    )


def test_html_writes_no_link_that_would_dangle_or_nest():
    doc = DoclingDocument(name="doc")
    doc.add_text(label=DocItemLabel.PAGE_HEADER, text="Header", content_layer="furniture")
    doc.add_heading("Scope")
    to_furniture = doc.add_text(label=DocItemLabel.TEXT, text="See the header.")
    to_furniture.targets = [FineRef(cref="#/texts/0")]  # not in the export: the default layer is the body
    to_nothing = doc.add_text(label=DocItemLabel.TEXT, text="See nothing.")
    to_nothing.targets = [FineRef(cref="#/texts/99")]  # no such item
    doc.add_table(data=TableData(num_rows=0, num_cols=0))
    to_empty = doc.add_text(label=DocItemLabel.TEXT, text="See the empty table.")
    to_empty.targets = [FineRef(cref="#/tables/0")]  # an empty table has no output
    external = doc.add_text(label=DocItemLabel.TEXT, text="DOI", hyperlink="https://doi.org/10.1000/1")
    external.targets = [FineRef(cref="#/texts/1")]  # a link cannot hold another link: the hyperlink stays
    doc.add_text(label=DocItemLabel.TEXT, text="Old link", hyperlink=Path("#sec-2"))  # not a target: left alone

    assert _body_html(doc) == (
        '<h2 id="texts-1">Scope</h2>\n'
        "<p>See the header.</p>\n"
        "<p>See nothing.</p>\n"
        "<p>See the empty table.</p>\n"
        '<p><a href="https://doi.org/10.1000/1">DOI</a></p>\n'
        '<p><a href="#sec-2">Old link</a></p>'
    )

    citing = doc.add_text(label=DocItemLabel.TEXT, text="See Scope.")
    citing.targets = [FineRef(cref="#/texts/1", range=(4, 9))]
    serializer = HTMLDocSerializer(doc=doc, params=HTMLParams(include_hyperlinks=False))
    assert "<p>See Scope.</p>\n</div>" in serializer.serialize().text


def test_html_aside_and_inline_quote():
    doc = DoclingDocument(name="doc")
    aside = doc.add_group(label=GroupLabel.ASIDE)
    doc.add_text(label=DocItemLabel.TEXT, text="Side note.", parent=aside)
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="quoted words",
        formatting=Formatting(bold=True, quote=True),
        hyperlink="https://example.com/source",
    )

    assert _body_html(doc) == (
        "<aside>\n<p>Side note.</p>\n</aside>\n"
        '<p><a href="https://example.com/source"><q><strong>quoted words</strong></q></a></p>'
    )


def test_markdown_keeps_link_text_quote_and_aside_as_plain_content():
    doc = _doc_with_targets()
    aside = doc.add_group(label=GroupLabel.ASIDE)
    doc.add_text(label=DocItemLabel.TEXT, text="Side note.", parent=aside)
    doc.add_text(label=DocItemLabel.TEXT, text="quoted words", formatting=Formatting(quote=True))

    assert doc.export_to_markdown() == (
        "## Scope\n\nFiller.\n\n| 42   |\n|------|\n\nSee Table 3 and Scope.\n\nSide note.\n\nquoted words"
    )


def test_doclang_named_group_round_trips_the_aside_label():
    from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
    from docling_core.transforms.serializer.doclang import DocLangDocSerializer, DocLangParams

    doc = DoclingDocument(name="doc")
    aside = doc.add_group(label=GroupLabel.ASIDE, name="sidebar")
    doc.add_text(label=DocItemLabel.TEXT, text="Side note.", parent=aside)

    doclang = DocLangDocSerializer(doc=doc, params=DocLangParams(add_named_groups=True)).serialize().text
    loaded = DocLangDocDeserializer().deserialize_str(doclang)

    assert '<label value="aside"/>' in doclang
    assert [(g.label, g.name) for g in loaded.groups] == [(GroupLabel.ASIDE, "sidebar")]
    assert loaded.texts[0].parent == loaded.groups[0].get_ref()
