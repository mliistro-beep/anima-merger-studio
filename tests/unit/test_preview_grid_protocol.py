"""The lines the grid script adds to the protocol: which cell starts, and which partial file."""

import pytest

from anima_merger.preview.run_process import (
    CellStart,
    PartialCreated,
    Saved,
    SheetSaved,
    parse_line,
)


def test_a_cell_line_says_which_cell_of_how_many_starts() -> None:
    assert parse_line("CELL: 3/12") == CellStart(3, 12)


@pytest.mark.parametrize("text", ["CELL: x/12", "CELL: 3", "CELL: -1/4", "CELL: 3/"])
def test_a_cell_line_that_is_not_two_numbers_is_not_an_event(text: str) -> None:
    assert parse_line(text) is None


def test_a_partial_line_may_name_the_file_it_created() -> None:
    assert parse_line("PARTIAL: created /g/cell_01.png.partial") == PartialCreated(
        "/g/cell_01.png.partial"
    )
    assert parse_line("PARTIAL: created") == PartialCreated(None)
    assert parse_line("PARTIAL: deleted") is None


def test_an_image_line_names_the_cell_image() -> None:
    assert parse_line("IMAGE: /g/cell_01.png") == Saved("/g/cell_01.png")


def test_a_sheet_line_names_the_sheet_written() -> None:
    assert parse_line("SHEET: /g/sheet.jpg") == SheetSaved("/g/sheet.jpg")
