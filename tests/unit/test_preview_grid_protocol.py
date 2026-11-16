"""The lines the grid script adds to the protocol: which cell starts, and which partial file."""

import pytest

from anima_merger.preview.run_process import (
    CellStart,
    DiffSaved,
    PartialCreated,
    Saved,
    ScoreLine,
    ScoresSaved,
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


def test_a_diff_and_a_csv_line_name_the_files_written_by_blocks() -> None:
    assert parse_line("DIFF: /g/diff_02.png") == DiffSaved("/g/diff_02.png")
    assert parse_line("CSV: /g/blocks.csv") == ScoresSaved("/g/blocks.csv")


def test_a_score_line_gives_the_scores_of_a_cell() -> None:
    assert parse_line("SCORE: cell_03.png 12.5 8.25 0.4") == ScoreLine(
        "cell_03.png", 12.5, 8.25, 0.4
    )
    assert parse_line("SCORE: cell_01.png 0 0 -") == ScoreLine("cell_01.png", 0.0, 0.0, None)


@pytest.mark.parametrize(
    "text",
    [
        "SCORE: cell_03.png 12.5 8.25",  # a field is missing
        "SCORE: cell_03.png 12.5 8.25 0.4 9",
        "SCORE: ../cell_03.png 1 1 1",
        "SCORE: cell_03.png x 1 1",
        "SCORE: cell_03.png nan 1 1",
        "SCORE: cell_03.png inf 1 1",
        "SCORE: cell_03.png -1 1 1",
        "SCORE: cell_03.png 1 1 -2",
        "SCORE: cell_03.png 1 1 y",
        "SCORE: cell_03.png 1_0 1 1",  # no digit separator
        "SCORE: cell_03.png 1e1 1 1",  # no exponent
        "SCORE: cell_03.png 0x10 1 1",
        "SCORE: cell_03.png +1 1 1",
        "SCORE: cell_03.png .5 1 1",
        "SCORE: cell_03.png 1. 1 1",
        "SCORE: cell_03.png \u0661 1 1",  # a digit that is not ASCII
        "SCORE:  cell_03.png 1 1 1",  # a space too many
        "SCORE: cell_03.png  1 1 1",
        "SCORE: cell_03.png 255.1 1 1",  # a mean difference is at most 255
        "SCORE: cell_03.png 1 100.1 1",  # a percentage is at most 100
        "SCORE: cell_03.png 1 1 10000.1",  # a share cannot pass 255 over the floor of the LoRA off
        "SCORE: cell_03.png 1 1 99999999",
    ],
)
def test_a_score_line_that_is_not_valid_is_not_an_event(text: str) -> None:
    assert parse_line(text) is None


def test_a_score_at_the_top_of_each_range_is_an_event() -> None:
    assert parse_line("SCORE: cell_03.png 255 100 10000.0") == ScoreLine(
        "cell_03.png", 255.0, 100.0, 10000.0
    )
    assert parse_line("SCORE: cell_03.png 0.000001 0.5 0.000000") == ScoreLine(
        "cell_03.png", 1e-06, 0.5, 0.0
    )


@pytest.mark.parametrize(
    "text",
    [
        "DIFF: /g/cell_02.png",  # a cell is not a difference image
        "DIFF: /g/diff_2.png",
        "DIFF: /g/diff_02.png.partial",  # not the final name
        "DIFF: /g/diff_02.png ",
        "DIFF: /g/../etc/passwd",
        "DIFF: /g/",
        "DIFF: ",
        "CSV: /g/blocks.csv.partial",
        "CSV: /g/other.csv",
        "CSV: /g/xblocks.csv",
        "CSV: ",
    ],
)
def test_a_diff_or_csv_line_that_is_not_a_final_name_is_not_an_event(text: str) -> None:
    assert parse_line(text) is None
