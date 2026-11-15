"""What `grid` remembers of the files the script says it made."""

import pytest

from anima_merger.cli_grid_report import GridReporter
from anima_merger.preview.run_process import (
    CellStart,
    Kept,
    PartialCreated,
    Saved,
    SheetSaved,
    Step,
)

ONE = "/g/cell_01.png.partial"
TWO = "/g/cell_02.png.partial"


def test_a_partial_file_the_script_made_is_unfinished_until_its_image_is_named() -> None:
    reporter = GridReporter(frozenset({ONE, TWO}))

    reporter(PartialCreated(ONE))
    reporter(PartialCreated(TWO))
    reporter(Saved("/g/cell_01.png"))

    assert reporter.unfinished == {TWO} and reporter.saved == 1


def test_a_file_that_is_not_one_of_the_cells_is_never_remembered() -> None:
    reporter = GridReporter(frozenset({ONE}))

    reporter(PartialCreated("/etc/passwd"))
    reporter(PartialCreated(None))

    assert reporter.unfinished == set()


def test_a_kept_image_is_not_unfinished_and_is_listed() -> None:
    reporter = GridReporter(frozenset({ONE}))
    reporter(PartialCreated(ONE))

    reporter(Kept(ONE))

    assert reporter.unfinished == set() and reporter.kept == [ONE]


def test_one_line_is_shown_for_each_cell_written_with_its_number_and_its_name(
    capsys: pytest.CaptureFixture[str],
) -> None:
    reporter = GridReporter(frozenset(), numbers={"/g/cell_02.png": 2}, total=9)

    reporter(CellStart(2, 9))
    reporter(Step(1, 2))
    reporter(Saved("/g/cell_02.png"))
    reporter.finish()

    assert capsys.readouterr().out.splitlines() == ["Cell 2/9 written: cell_02.png"]


def test_an_image_that_is_not_a_cell_of_this_run_is_shown_by_its_name_alone(
    capsys: pytest.CaptureFixture[str],
) -> None:
    reporter = GridReporter(frozenset(), numbers={"/g/cell_02.png": 2}, total=9)

    reporter(Saved("/g/other\x1b.png"))

    assert capsys.readouterr().out.splitlines() == ["Cell written: other\\x1b.png"]


def test_the_path_of_an_image_is_matched_in_its_normal_form(
    capsys: pytest.CaptureFixture[str],
) -> None:
    reporter = GridReporter(frozenset(), numbers={"/g/cell_02.png": 2}, total=3)

    reporter(Saved("/g/./cell_02.png"))

    assert capsys.readouterr().out == "Cell 2/3 written: cell_02.png\n"


def test_the_sheets_that_were_written_are_remembered_and_not_shown_yet(
    capsys: pytest.CaptureFixture[str],
) -> None:
    reporter = GridReporter(frozenset())

    reporter(SheetSaved("/g/sheet_z01.jpg"))
    reporter(SheetSaved("/g/sheet_z02.jpg"))

    assert reporter.sheets == ["/g/sheet_z01.jpg", "/g/sheet_z02.jpg"]
    assert capsys.readouterr().out == ""
