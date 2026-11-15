"""What `grid` remembers of the files the script says it made."""

import pytest

from anima_merger.cli_grid_report import GridReporter
from anima_merger.preview.run_process import CellStart, Kept, PartialCreated, Saved, Step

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


def test_the_cell_and_the_images_are_shown(capsys: pytest.CaptureFixture[str]) -> None:
    reporter = GridReporter(frozenset())

    reporter(CellStart(2, 9))
    reporter(Step(1, 2))
    reporter(Saved("/g/cell_02.png"))
    reporter.finish()

    assert capsys.readouterr().out.splitlines() == ["Cell 2/9", "Image written: /g/cell_02.png"]
