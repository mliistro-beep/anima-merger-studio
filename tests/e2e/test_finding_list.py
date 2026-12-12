"""The list of warnings and errors of a page (M4.10b4): each finding of a job, or of a check read
in the app, is a row with a ? that opens the card explaining it."""

from pathlib import Path

from PySide6.QtWidgets import QApplication

from anima_merger.core.safety_types import Code, Reliability, warning
from anima_merger.jobs.events import ErrorEvent, FindingEvent
from anima_merger.ui.analysis_page import AnalysisPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.merge_page import MergePage
from anima_merger.ui.widgets.finding_list import FindingList
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.finding_rows import FindingRow, rows_of_findings

from .helpers import wait_until
from .merge_helpers import FakeMerge, fill

ZEROED = FindingEvent(
    level="warning", code="precision_zeroed", reliability="certain", message="2 values zeroed"
)
UNKNOWN = FindingEvent(level="error", code="from_a_newer_app", reliability="probable", message="x")


def test_a_check_shows_its_findings_with_a_button_for_each_card(
    page: MergePage, fake: FakeMerge, models: tuple[Path, Path, Path], out: Path
) -> None:
    fake.findings = [ZEROED, UNKNOWN]
    fill(page, models[0], models[1], out)
    assert not page.finding_list.isVisibleTo(page)

    page.check_button.click()
    wait_until(lambda: "passed" in page.check_headline_label.text())

    assert page.finding_list.isVisibleTo(page)
    assert [row.text for row in page.finding_list.rows()] == [
        "Warning [certo]: 2 values zeroed",
        "Error [probabile]: x",
    ]
    (button,) = page.finding_list.buttons  # the unknown code has no card
    button.open_card()
    assert button.dialog is not None
    assert button.dialog.windowTitle() == "Some values were rounded to zero"
    button.dialog.close()


def test_a_new_job_clears_the_findings_of_the_last_one(
    page: MergePage, fake: FakeMerge, models: tuple[Path, Path, Path], out: Path
) -> None:
    fake.findings = [ZEROED]
    fill(page, models[0], models[1], out)
    page.check_button.click()
    wait_until(lambda: bool(page.finding_list.rows()))

    fake.findings = []
    page.check_button.click()
    wait_until(lambda: len(fake.calls) == 2 and "passed" in page.check_headline_label.text())

    assert page.finding_list.rows() == ()
    assert not page.finding_list.isVisibleTo(page)


def test_every_page_with_a_job_or_a_check_has_a_finding_list(window: MainWindow) -> None:
    pages = ("merge", "bake", "lora-merge", "extract", "lora-resize", "convert")
    for key in (*pages, "compat-fix", "preview", "analysis", "compatibility"):
        window.show_page(key)
        page = window.stack.currentWidget()
        assert isinstance(getattr(page, "finding_list", None), FindingList), key


def test_the_card_follows_the_language_of_the_app(qtbot: object, window: MainWindow) -> None:
    found = FindingList(lambda: "it")
    found.set_rows(rows_of_findings([warning(Code.REMAP_NO_BLOCKS, "m", Reliability.CERTAIN)]))
    (button,) = found.buttons
    button.open_card()
    assert button.dialog is not None
    assert button.dialog.windowTitle() == "Nessun blocco è stato spostato"
    button.dialog.close()
    found.set_rows([FindingRow("plain", None)])
    assert found.buttons == []


def test_new_rows_take_the_place_of_the_old_ones(qtbot: object) -> None:
    found = FindingList(lambda: "en")
    found.show()
    found.set_rows(rows_of_findings([warning(Code.PRECISION_ZEROED, "first")]))
    (first,) = found.buttons

    found.set_rows(rows_of_findings([warning(Code.REMAP_NO_BLOCKS, "second")]))
    QApplication.processEvents()  # Qt shows a widget added to a shown layout later

    (second,) = found.buttons
    assert not first.isVisible() and second.isVisible()
    assert second.accessibleDescription() == "Warning [certo]: second"
    assert [b for b in found.findChildren(HelpButton) if b.isVisible()] == [second]
    found.clear()
    assert not found.isVisible() and found.buttons == []


def test_a_job_that_stops_with_an_error_shows_the_card_of_its_group(
    page: MergePage, fake: FakeMerge, models: tuple[Path, Path, Path], out: Path
) -> None:
    fake.check_lines = ["error: not an Anima checkpoint"]
    fake.exit_code = 1
    fake.errors = [ErrorEvent(group="not-anima", message="not an Anima checkpoint")]
    fill(page, models[0], models[1], out)

    page.check_button.click()
    wait_until(lambda: bool(page.finding_list.rows()))

    assert page.finding_list.rows() == (
        FindingRow("Error: not an Anima checkpoint", "errors.error.not-anima"),
    )
    (button,) = page.finding_list.buttons
    button.open_card()
    assert button.dialog is not None
    assert button.dialog.windowTitle() == "The file is not an Anima model this version can use"
    button.dialog.close()


def test_an_analysis_of_a_file_that_is_not_a_model_shows_the_card(
    window: MainWindow, tmp_path: Path
) -> None:
    window.show_page("analysis")
    page = window.stack.currentWidget()
    assert isinstance(page, AnalysisPage)
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b'\x08\x00\x00\x00\x00\x00\x00\x00{"a":1}')
    page.fields.file.set_path(str(bad))
    wait_until(lambda: not any(p.is_reading() for p in page.fields.pickers()))
    wait_until(lambda: not page.is_checking_form())
    assert page.run_button.isEnabled()  # the run, not the form, finds what the file is
    page.run_button.click()
    wait_until(lambda: not page.is_running())

    assert [row.card_key for row in page.finding_list.rows()] == ["errors.error.file-format"]
