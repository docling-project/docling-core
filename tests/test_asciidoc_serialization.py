"""Test AsciiDoc serialization.

These tests leverage DOCLING_GEN_TEST_DATA via GEN_TEST_DATA to optionally
generate or update the golden files. Additionally, if a golden file does not
exist, the test will create it to bootstrap the baseline.

The golden files were checked with Asciidoctor, which renders each of them without
any warning (`asciidoctor --failure-level=WARN tests/data/doc/*.gt.adoc`).
"""

from pathlib import Path

import pytest
import yaml
from PIL import Image as PILImage
from pydantic import AnyUrl

from docling_core.transforms.serializer.asciidoc import (
    AsciiDocDocSerializer,
    AsciiDocParams,
    _escape_inline,
)
from docling_core.types.doc import (
    CodeLanguageLabel,
    DocItemLabel,
    DoclingDocument,
    Formatting,
    ImageRef,
    ImageRefMode,
    Script,
    Size,
    TableCell,
    TableData,
)

from .test_data_gen_flag import GEN_TEST_DATA


def verify_or_update(exp_file: Path, actual: str):
    exp_file.parent.mkdir(parents=True, exist_ok=True)
    # If GEN_TEST_DATA is enabled or the expected file is missing, write/update it
    if GEN_TEST_DATA or not exp_file.exists():
        with open(exp_file, "w", encoding="utf-8") as f:
            f.write(f"{actual}\n")
    else:
        with open(exp_file, encoding="utf-8") as f:
            expected = f.read().rstrip()
        assert expected == actual


def _serialize(doc: DoclingDocument, **params) -> str:
    return AsciiDocDocSerializer(doc=doc, params=AsciiDocParams(**params)).serialize().text


# ---------------------------------------------------------------------------
# Golden files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src",
    [
        "activities.json",
        "2408.09869v3_enriched.json",
        "polymers.json",
        "inline_and_formatting.yaml",
    ],
)
def test_asciidoc_test_documents(src: str):
    path = Path("./tests/data/doc") / src
    doc = DoclingDocument.load_from_json(path) if path.suffix == ".json" else DoclingDocument.load_from_yaml(path)
    verify_or_update(exp_file=path.with_suffix(".gt.adoc"), actual=_serialize(doc))


def test_asciidoc_dummy_doc():
    src = Path("./tests/data/doc/dummy_doc.yaml")
    with open(src, encoding="utf-8") as fp:
        doc = DoclingDocument.model_validate(yaml.safe_load(fp))
    verify_or_update(exp_file=src.with_suffix(".gt.adoc"), actual=_serialize(doc))


def test_asciidoc_constructed_doc(sample_doc: DoclingDocument):
    verify_or_update(exp_file=Path("./tests/data/doc/construct_doc.gt.adoc"), actual=_serialize(sample_doc))


def test_asciidoc_constructed_rich_table_doc(rich_table_doc: DoclingDocument):
    verify_or_update(
        exp_file=Path("./tests/data/doc/construct_rich_table_doc.gt.adoc"), actual=_serialize(rich_table_doc)
    )


def test_asciidoc_page_break_placeholder():
    src = Path("./tests/data/doc/activities.json")
    doc = DoclingDocument.load_from_json(src)
    actual = _serialize(doc, page_break_placeholder="<<<")
    verify_or_update(exp_file=Path("./tests/data/doc/activities_pb.gt.adoc"), actual=actual)
    # a page break ends the list, which then starts again after it
    assert "* -Another activity item\n\n<<<\n\n* -Yet another one" in actual


# ---------------------------------------------------------------------------
# Headings
# ---------------------------------------------------------------------------


def test_asciidoc_title_becomes_document_title():
    doc = DoclingDocument(name="t")
    doc.add_text(label=DocItemLabel.TEXT, text="Before the title")
    doc.add_title(text="Main title")
    doc.add_title(text="Second title")
    actual = _serialize(doc)
    assert actual == "= Main title\n\nBefore the title\n\n[discrete]\n= Second title"


def test_asciidoc_title_of_a_fragment_is_kept_in_place():
    doc = DoclingDocument(name="t")
    title = doc.add_title(text="Main title")
    assert AsciiDocDocSerializer(doc=doc).serialize(item=title).text == "= Main title"


def test_asciidoc_section_levels_never_skip_a_level():
    doc = DoclingDocument(name="t")
    for level in (2, 3, 1, 4, 9, 3):
        doc.add_heading(text=f"Level {level}", level=level)
    actual = _serialize(doc)
    assert actual.split("\n\n") == [
        "== Level 2",  # the first section is level 1
        "=== Level 3",
        "== Level 1",
        "=== Level 4",
        "==== Level 9",
        "==== Level 3",
    ]


def test_asciidoc_section_level_is_capped():
    doc = DoclingDocument(name="t")
    for level in range(1, 8):
        doc.add_heading(text=f"Level {level}", level=level)
    assert _serialize(doc).split("\n\n")[-1] == "====== Level 7"


def test_asciidoc_heading_in_list_is_discrete():
    doc = DoclingDocument(name="t")
    lg = doc.add_list_group()
    li = doc.add_list_item(text="Item", parent=lg)
    doc.add_heading(text="Inner heading", level=1, parent=li)
    assert _serialize(doc) == "* Item\n+\n[discrete]\n== Inner heading"


# ---------------------------------------------------------------------------
# Lists
# ---------------------------------------------------------------------------


def test_asciidoc_nested_lists():
    doc = DoclingDocument(name="t")
    outer = doc.add_list_group()
    doc.add_list_item(text="a", parent=outer)
    li = doc.add_list_item(text="b", parent=outer)
    inner = doc.add_list_group(parent=li)
    doc.add_list_item(text="b1", enumerated=True, parent=inner)
    li2 = doc.add_list_item(text="b2", enumerated=True, parent=inner)
    innermost = doc.add_list_group(parent=li2)
    doc.add_list_item(text="b2x", parent=innermost)
    doc.add_list_item(text="c", parent=outer)
    assert _serialize(doc) == "* a\n* b\n.. b1\n.. b2\n*** b2x\n* c"


def test_asciidoc_ordered_list_start():
    doc = DoclingDocument(name="t")
    lg = doc.add_list_group()
    doc.add_list_item(text="three", enumerated=True, marker="3.", parent=lg)
    doc.add_list_item(text="four", enumerated=True, marker="4.", parent=lg)
    assert _serialize(doc) == "[start=3]\n. three\n. four"


def test_asciidoc_adjacent_lists_are_kept_apart():
    doc = DoclingDocument(name="t")
    for enumerated in (False, True):
        lg = doc.add_list_group()
        doc.add_list_item(text="x", enumerated=enumerated, parent=lg)
    assert _serialize(doc) == "* x\n\n//-\n\n. x"


def test_asciidoc_list_starting_with_sublist_hangs_it_on_an_empty_item():
    doc = DoclingDocument(name="t")
    lg = doc.add_list_group()
    sub = doc.add_list_group(parent=lg)
    doc.add_list_item(text="nested", parent=sub)
    doc.add_list_item(text="top", parent=lg)
    assert _serialize(doc) == "* {empty}\n** nested\n* top"


def test_asciidoc_list_item_continuation_blocks():
    doc = DoclingDocument(name="t")
    lg = doc.add_list_group()
    li = doc.add_list_item(text="item", parent=lg)
    doc.add_text(label=DocItemLabel.TEXT, text="attached paragraph", parent=li)
    doc.add_code(text="x = 1", code_language=CodeLanguageLabel.PYTHON, parent=li)
    doc.add_list_item(text="next", parent=lg)
    assert _serialize(doc) == ("* item\n+\nattached paragraph\n+\n[source,python]\n----\nx = 1\n----\n* next")


def test_asciidoc_list_item_multi_block_continuation_uses_an_open_block():
    doc = DoclingDocument(name="t")
    lg = doc.add_list_group()
    li = doc.add_list_item(text="item", parent=lg)
    doc.add_code(text="a\n\nb", parent=li)
    assert _serialize(doc) == "* item\n+\n--\n----\na\n\nb\n----\n--"


def test_asciidoc_list_item_line_breaks():
    doc = DoclingDocument(name="t")
    lg = doc.add_list_group()
    doc.add_list_item(text="first line\n\nsecond line", parent=lg)
    assert _serialize(doc) == "* first line +\nsecond line"


def test_asciidoc_checkboxes_form_a_checklist():
    doc = DoclingDocument(name="t")
    doc.add_text(label=DocItemLabel.CHECKBOX_SELECTED, text="done")
    doc.add_text(label=DocItemLabel.CHECKBOX_UNSELECTED, text="todo")
    assert _serialize(doc) == "* [x] done\n\n* [ ] todo"


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _cell(text: str, row: int, col: int, row_span: int = 1, col_span: int = 1, **kwargs) -> TableCell:
    return TableCell(
        text=text,
        start_row_offset_idx=row,
        end_row_offset_idx=row + row_span,
        start_col_offset_idx=col,
        end_col_offset_idx=col + col_span,
        **kwargs,
    )


def test_asciidoc_table_spans_and_header_cells():
    doc = DoclingDocument(name="t")
    cells = [
        _cell("Name", 0, 0, row_span=2, column_header=True),
        _cell("Scores", 0, 1, col_span=2, column_header=True),
        _cell("A", 1, 1, column_header=True),
        _cell("B", 1, 2, column_header=True),
        _cell("x | y", 2, 0, row_header=True),
        _cell("1", 2, 1),
        _cell("2", 2, 2),
    ]
    doc.add_table(data=TableData(num_rows=3, num_cols=3, table_cells=cells))
    assert _serialize(doc) == ('[%header,cols="3*"]\n|===\n.2+|Name\n2+|Scores\nh|A\nh|B\nh|x \\| y\n|1\n|2\n|===')


def test_asciidoc_table_without_header_flags_keeps_first_row_as_header():
    doc = DoclingDocument(name="t")
    cells = [_cell(t, r, c) for r, row in enumerate([["a", "b"], ["c", ""]]) for c, t in enumerate(row)]
    doc.add_table(data=TableData(num_rows=2, num_cols=2, table_cells=cells))
    assert _serialize(doc) == '[%header,cols="2*"]\n|===\n|a\n|b\n|c\n|\n|==='


def test_asciidoc_table_caption_and_footnote():
    doc = DoclingDocument(name="t")
    table = doc.add_table(data=TableData(num_rows=1, num_cols=1, table_cells=[_cell("v", 0, 0)]))
    table.captions.append(doc.add_text(label=DocItemLabel.CAPTION, text="Table 1: values").get_ref())
    table.footnotes.append(doc.add_text(label=DocItemLabel.FOOTNOTE, text="a note").get_ref())
    assert _serialize(doc) == (
        ':figure-caption!:\n:table-caption!:\n\n.Table 1: values\n[%header,cols="1*"]\n|===\n|v\n|===\n\na note'
    )


def test_asciidoc_rich_table_cell_with_block_content_gets_asciidoc_style(rich_table_doc: DoclingDocument):
    actual = _serialize(rich_table_doc)
    assert "\na|* list item 1\n* list item 2" in actual


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------


def _picture_doc(image: ImageRef | None) -> DoclingDocument:
    doc = DoclingDocument(name="t")
    pic = doc.add_picture(image=image)
    pic.captions.append(doc.add_text(label=DocItemLabel.CAPTION, text="Figure 1: a duck").get_ref())
    return doc


def test_asciidoc_picture_placeholder():
    assert _serialize(_picture_doc(None)) == "Figure 1: a duck\n\n// image"


def test_asciidoc_picture_referenced():
    image = ImageRef(mimetype="image/png", dpi=72, size=Size(width=1, height=1), uri=Path("img dir/duck.png"))
    actual = _serialize(_picture_doc(image), image_mode=ImageRefMode.REFERENCED)
    assert actual == (":figure-caption!:\n:table-caption!:\n\n.Figure 1: a duck\nimage::img%20dir/duck.png[Image]")


def test_asciidoc_picture_embedded():
    image = ImageRef.from_pil(PILImage.new("RGB", (2, 2)), dpi=72)
    actual = _serialize(_picture_doc(image), image_mode=ImageRefMode.EMBEDDED)
    assert "\n.Figure 1: a duck\nimage::data:image/png;base64," in actual
    assert actual.endswith("[Image]")


# ---------------------------------------------------------------------------
# Code and formulas
# ---------------------------------------------------------------------------


def test_asciidoc_code_block_delimiter_is_longer_than_any_line():
    doc = DoclingDocument(name="t")
    doc.add_code(text="before\n----\nafter", code_language=CodeLanguageLabel.BASH)
    assert _serialize(doc) == "[source,bash]\n-----\nbefore\n----\nafter\n-----"


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("x_y*z", "``+x_y*z+``"),
        ("a + b", "``pass:c[a + b]``"),
        ("arr[0]", "``+arr[0]+``"),
        (" padded ", "``pass:c[ padded ]``"),
        ("`tick` ]", "``pass:c[`tick` \\]]``"),
    ],
)
def test_asciidoc_inline_code(code: str, expected: str):
    doc = DoclingDocument(name="t")
    para = doc.add_text(label=DocItemLabel.TEXT, text="")
    group = doc.add_inline_group(parent=para)
    doc.add_text(label=DocItemLabel.TEXT, text="Run ", parent=group)
    doc.add_code(text=code, parent=group)
    assert _serialize(doc) == f"Run {expected}"


def test_asciidoc_formulas():
    doc = DoclingDocument(name="t")
    doc.add_formula(text="x^2 + y_1")
    para = doc.add_text(label=DocItemLabel.TEXT, text="")
    group = doc.add_inline_group(parent=para)
    doc.add_text(label=DocItemLabel.TEXT, text="where ", parent=group)
    doc.add_formula(text="[a, b]", parent=group)
    doc.add_formula(text="", orig="garbled")
    assert _serialize(doc) == (
        ":stem: latexmath\n\n[stem]\n++++\nx^2 + y_1\n++++\n\nwhere stem:[[a, b\\]]\n\n// formula-not-decoded"
    )


# ---------------------------------------------------------------------------
# Inline formatting and hyperlinks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("formatting", "expected"),
    [
        (Formatting(bold=True), "**word one**"),
        (Formatting(italic=True), "__word one__"),
        (Formatting(underline=True), "[.underline]##word one##"),
        (Formatting(strikethrough=True), "[.line-through]##word one##"),
        (Formatting(script=Script.SUB), "~word{nbsp}one~"),
        (Formatting(script=Script.SUPER), "^word{nbsp}one^"),
        (Formatting(bold=True, italic=True), "__**word one**__"),
    ],
)
def test_asciidoc_formatting(formatting: Formatting, expected: str):
    doc = DoclingDocument(name="t")
    para = doc.add_text(label=DocItemLabel.TEXT, text="")
    group = doc.add_inline_group(parent=para)
    doc.add_text(label=DocItemLabel.TEXT, text="x", parent=group)
    # the whitespace of a run stays outside of the markup
    doc.add_text(label=DocItemLabel.TEXT, text=" word one ", formatting=formatting, parent=group)
    doc.add_text(label=DocItemLabel.TEXT, text="y", parent=group)
    assert _serialize(doc) == f"x {expected} y"


@pytest.mark.parametrize(
    ("text", "hyperlink", "expected"),
    [
        ("docling", "https://github.com/docling-project", "link:https://github.com/docling-project[docling]"),
        ("init", "https://x.org/__init__.py", "link:++https://x.org/__init__.py++[init]"),
        ("a=b", "https://x.org/q?a=b", 'link:https://x.org/q?a=b["a=b"]'),
        ("[1]", "https://x.org/a b", "link:https://x.org/a%20b[[1\\]]"),
        ("path", Path("docs/my file.pdf"), "link:docs/my%20file.pdf[path]"),
        ("anchor", Path("#section"), "link:++#section++[anchor]"),
    ],
)
def test_asciidoc_hyperlinks(text: str, hyperlink: str | Path, expected: str):
    doc = DoclingDocument(name="t")
    link = hyperlink if isinstance(hyperlink, Path) else AnyUrl(hyperlink)
    doc.add_text(label=DocItemLabel.TEXT, text=text, hyperlink=link)
    assert _serialize(doc) == expected


def test_asciidoc_unsafe_hyperlink_keeps_only_the_text():
    doc = DoclingDocument(name="t")
    doc.add_text(label=DocItemLabel.TEXT, text="click", hyperlink=AnyUrl("javascript:alert(1)"))
    assert _serialize(doc) == "click"


# ---------------------------------------------------------------------------
# Escaping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("snake_case and a*b", "snake_case and a*b"),
        ("*bold* and _it_", "pass:[*]boldpass:[*] and pass:[_]itpass:[_]"),
        ("__init__", "pass:[__]initpass:[__]"),
        ("C++ and C#", "Cpass:[++] and Cpass:[#]"),
        ("x^2 and ~5", "xpass:[^]2 and pass:[~]5"),
        ("{author} and {1,2}", "pass:[{]author} and {1,2}"),
        ("C:\\temp", "C:{backslash}temp"),
        ("[[id]] <<ref>> ((term))", "pass:[[][id]] pass:c[<]<ref>> pass:[(](term))"),
        ("&amp; and AT&T", "pass:c[&]amp; and AT&T"),
        ("see link:x[y]", "see linkpass:[:]x[y]"),
        ("Term:: def and std::vector", "Term{two-colons} def and std::vector"),
    ],
)
def test_asciidoc_escape_inline(text: str, expected: str):
    assert _escape_inline(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("* not a list", "pass:[*] not a list"),
        (". not a list", "{empty}. not a list"),
        (".NET", "{empty}.NET"),
        ("1. not a list", "{empty}1. not a list"),
        ("== not a heading", "{empty}== not a heading"),
        ("// not a comment", "{empty}// not a comment"),
        (":name: value", "{empty}:name: value"),
        ("NOTE: not an admonition", "{empty}NOTE: not an admonition"),
        ("include::other.adoc[]", "{empty}include::other.adoc[]"),
        ("[1] ref and [2]", "{empty}[1] ref and [2]"),
        ("-not a list", "-not a list"),
        ("one\n// two", "one +\n{empty}// two"),
        ("ends with +", "ends with pass:[+]"),
    ],
)
def test_asciidoc_escape_paragraph(text: str, expected: str):
    doc = DoclingDocument(name="t")
    doc.add_text(label=DocItemLabel.TEXT, text=text)
    assert _serialize(doc) == expected


def test_asciidoc_escaping_can_be_disabled():
    doc = DoclingDocument(name="t")
    doc.add_text(label=DocItemLabel.TEXT, text="*already* AsciiDoc")
    assert _serialize(doc, escape_special_chars=False) == "*already* AsciiDoc"


# ---------------------------------------------------------------------------
# Other items
# ---------------------------------------------------------------------------


def test_asciidoc_key_value_and_form_placeholders(sample_doc: DoclingDocument):
    actual = _serialize(sample_doc)
    assert "// missing-key-value-item" in actual
    assert "// missing-form-item" in actual


def test_asciidoc_underline_and_strikethrough_share_one_mark():
    doc = DoclingDocument(name="t")
    doc.add_text(
        label=DocItemLabel.TEXT,
        text="both",
        formatting=Formatting(underline=True, strikethrough=True, bold=True),
        hyperlink=AnyUrl("https://x.org"),
    )
    # the formatting wraps the link: a role is not recognized inside the text of a link macro
    assert _serialize(doc) == "[.underline.line-through]##**link:https://x.org/[both]**##"
