"""Search a loaded DocLang document, with the rules of the dclq CLI."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from dclq.document import DclqError, LoadedDocument, Unit
from docling_core.types.doc import SectionHeaderItem, TitleItem


@dataclass(frozen=True)
class SectionMatch:
    """One match of a section search.

    Attributes:
        xpath: The first XPath of the displayed unit.
        text: The display text of the unit.
        unit: The displayed unit.
    """

    xpath: str
    text: str
    unit: Unit


def compile_patterns(patterns: Iterable[str], *, fixed: bool, ignore_case: bool, word: bool) -> list[re.Pattern[str]]:
    """Compile the search patterns like the CLI does.

    `fixed` quotes each pattern as a literal, `word` matches whole words only.
    """
    flags = re.IGNORECASE if ignore_case else 0
    regexes: list[re.Pattern[str]] = []
    for pattern in patterns:
        expression = re.escape(pattern) if fixed else pattern
        if word:
            expression = rf"(?<!\w)(?:{expression})(?!\w)"
        try:
            regexes.append(re.compile(expression, flags))
        except re.error as exc:
            raise DclqError(f"invalid regular expression {pattern!r}: {exc}") from exc
    return regexes


def find_matches(text: str, regexes: Iterable[re.Pattern[str]]) -> list[dict[str, Any]]:
    """Return the match spans of `text`, merged and sorted."""
    matches = {(match.start(), match.end(), match.group(0)) for regex in regexes for match in regex.finditer(text)}
    return [{"start": start, "end": end, "text": value} for start, end, value in sorted(matches)]


def filter_units(
    loaded: LoadedDocument,
    *,
    within_xpath: str | None = None,
    section: bool = False,
    layer: str = "all",
    types: set[str] | None = None,
    pages: set[int] | None = None,
) -> tuple[list[Unit], list[Unit]]:
    """Return the candidate units and the context units, filtered like the CLI.

    With `section` set, `within_xpath` must select headings and only the units
    below them are kept. With no `types`, the default candidate filter drops
    container units, page headers and footers, and units whose display unit is
    another unit.

    Raises:
        DclqError: If `section` is set without a heading selection.
    """
    requested_types = types or set()
    within_paths: set[str] | None = None
    section_refs: set[str] = set()
    if within_xpath:
        within_paths = loaded.selected_paths(within_xpath)
        if section:
            for xpath in within_paths:
                target = loaded.source_map.targets_by_xpath.get(xpath)
                item = loaded.target_item(target) if target is not None else None
                if not isinstance(item, (TitleItem, SectionHeaderItem)):
                    raise DclqError("--section requires --within-xpath to select headings")
                section_refs.add(item.self_ref)
    elif section:
        raise DclqError("--section requires --within-xpath")

    def boundary(unit: Unit) -> bool:
        if layer != "all" and unit.layer != layer:
            return False
        if pages is not None and not (set(unit.pages) & pages):
            return False
        if section_refs and not any(loaded.is_descendant(unit.item_ref, ref) for ref in section_refs):
            return False
        if (
            within_paths
            and not section_refs
            and not any(
                xpath == parent or xpath.startswith(parent + "/") for xpath in unit.xpaths for parent in within_paths
            )
        ):
            return False
        return True

    context_units = [unit for unit in loaded.context_units if boundary(unit)]
    if not ({"page_header", "page_footer"} & requested_types):
        context_units = [unit for unit in context_units if unit.logical_type not in {"page_header", "page_footer"}]
    candidates = [unit for unit in loaded.units if boundary(unit)]
    if requested_types:
        candidates = [unit for unit in candidates if _type_matches(unit.logical_type, requested_types)]
    else:
        candidates = [
            unit
            for unit in candidates
            if not unit.container
            and unit.logical_type not in {"page_header", "page_footer"}
            and loaded.display_unit(unit) is unit
        ]
    return candidates, context_units


def _type_matches(logical_type: str, requested: set[str]) -> bool:
    return logical_type in requested or ("table_cell" in requested and logical_type in {"index_cell", "chart_cell"})


def search_section(
    loaded: LoadedDocument,
    pattern: str,
    heading_xpath: str,
    *,
    fixed: bool = True,
    ignore_case: bool = False,
) -> list[SectionMatch]:
    """Search one heading section of an already loaded document.

    The matches follow the rules of ``dclq grep --section``: only units below
    the heading, filtered like the CLI's default candidate filter, in document
    order, and each displayed unit at most once.

    Args:
        loaded: The loaded document to search.
        pattern: The text to search for.
        heading_xpath: XPath that selects the heading(s) of the section.
        fixed: Treat the pattern as a literal string, not a regular expression.
        ignore_case: Match without regard to case.

    Returns:
        The matches, in document order.

    Raises:
        DclqError: If `heading_xpath` does not select headings.
    """
    regexes = compile_patterns([pattern], fixed=fixed, ignore_case=ignore_case, word=False)
    candidates, _ = filter_units(loaded, within_xpath=heading_xpath, section=True)
    matches: list[SectionMatch] = []
    seen: set[str] = set()
    for unit in candidates:
        if not find_matches(unit.text, regexes):
            continue
        display = loaded.display_unit(unit)
        if display.xpath in seen:
            continue
        seen.add(display.xpath)
        matches.append(SectionMatch(xpath=display.xpath, text=display.text, unit=display))
    return matches
