import json
from pathlib import Path

from dclq import search_section
from dclq.cli import main
from dclq.document import LoadedDocument

FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "data" / "doc" / "hierarchized.dclg.xml"


def test_search_section_returns_the_cli_matches(capsys) -> None:
    loaded = LoadedDocument.load(str(FIXTURE))

    assert (
        main(
            [
                "grep",
                "-F",
                "List item",
                str(FIXTURE),
                "--within-xpath",
                "/heading[7]",
                "--section",
                "--format",
                "json",
            ]
        )
        == 0
    )
    records = json.loads(capsys.readouterr().out)
    cli_xpaths = [record["xpaths"][0] for record in records]

    matches = search_section(loaded, "List item", "/heading[7]")

    assert [match.xpath for match in matches] == cli_xpaths
    assert matches
    for match in matches:
        # A match is usable as the reference of the next read.
        assert loaded.source_map.targets_by_xpath[match.xpath].item_ref is not None


def test_search_section_outside_the_section_returns_nothing() -> None:
    loaded = LoadedDocument.load(str(FIXTURE))

    assert search_section(loaded, "List item", "/heading[6]") == []
