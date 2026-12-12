# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

"""Check that Markdown tables retain numeric strings in their original cells."""

import pytest
from markdown_it import MarkdownIt

from docling_core.types.doc import DoclingDocument, TableCell, TableData


@pytest.mark.parametrize("compact_tables", [False, True], ids=["padded", "compact"])
@pytest.mark.parametrize(
    "values",
    [
        ["000123", "000124"],
        ["0.0500", "1.0000"],
        ["1.2300e-07", "6.0200E+23"],
        ["-0.000", "+0.050"],
        ["9007199254740993", "18446744073709551615"],
    ],
    ids=["leading-zeros", "trailing-zeros", "scientific-notation", "signed-values", "large-integers"],
)
def test_markdown_table_numeric_cell_fidelity(compact_tables: bool, values: list[str]):
    """Compare parsed table cells, including the record associated with each value."""
    rows = [["Record", "Result"], ["Sample A", values[0]], ["Sample B", values[1]]]
    doc = DoclingDocument(name="numeric_fidelity")
    doc.add_table(
        data=TableData(
            num_rows=len(rows),
            num_cols=2,
            table_cells=[
                TableCell(
                    text=text,
                    start_row_offset_idx=row_idx,
                    end_row_offset_idx=row_idx + 1,
                    start_col_offset_idx=col_idx,
                    end_col_offset_idx=col_idx + 1,
                    column_header=row_idx == 0,
                )
                for row_idx, row in enumerate(rows)
                for col_idx, text in enumerate(row)
            ],
        )
    )

    markdown = doc.export_to_markdown(compact_tables=compact_tables)
    parsed_rows: list[list[str]] = []
    for token in MarkdownIt("commonmark").enable("table").parse(markdown):
        if token.type == "tr_open":
            parsed_rows.append([])
        elif token.type == "inline":
            parsed_rows[-1].append(token.content)

    assert parsed_rows == rows
