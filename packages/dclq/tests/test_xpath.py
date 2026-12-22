"""XPath expressions used to select and search DocLang evidence."""

import json
from pathlib import Path

import pytest
from dclq.cli import main
from dclq.document import LoadedDocument


@pytest.fixture(params=["", ' xmlns="https://www.doclang.ai/ns/v0"'], ids=["unnamespaced", "namespaced"])
def manual(tmp_path: Path, request) -> Path:
    path = tmp_path / "manual.dclg.xml"
    path.write_text(
        f'<doclang{request.param} xml:lang="en">'
        '<heading level="1">Install /opt/app</heading><text>Restart the service.</text>'
        '<heading level="1">Other services</heading><text>Restart the database.</text>'
        "</doclang>",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("""concat('Use /opt/app', " or /etc/app")""", "Use /opt/app or /etc/app"),
        ("count(/heading /@level)", 2),
        ("string((/heading)[1] /attribute :: level)", "1"),
        ("count(/heading[attribute::level = '1'])", 2),
        ("count(/heading[1]/namespace::xml)", 1),
        ("count(/d:doclang)", 1),
        ("string(/doclang/@xml:lang)", "en"),
        ("count(/child::d:doclang/child::heading)", 2),
        ("count(/)", 1),
        ("count(/doclang/* /@level)", 2),
        ("count(/heading) * /heading[1]/@level", 2),
        ("count(/heading | /text[1]) div count(/heading)", 1.5),
    ],
)
def test_evaluate_xpath_shorthand(manual: Path, expression: str, expected: object) -> None:
    assert LoadedDocument.load(str(manual)).evaluate_xpath(expression) == expected


def test_grep_section_with_a_path_in_its_heading(manual: Path, capsys) -> None:
    xpath = """/heading[. = "Install /opt/app"]"""
    assert main(["grep", "Restart", str(manual), "--within-xpath", xpath, "--section", "--format", "json"]) == 0
    (match,) = json.loads(capsys.readouterr().out)
    assert match["text"] == "Restart the service."
    assert main(["select", str(manual), match["xpaths"][0], "--format", "text"]) == 0
    assert capsys.readouterr().out.strip() == match["text"]
