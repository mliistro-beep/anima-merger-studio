"""The History page: the journal listed newest first, the search and filters, the detail of an
entry with its picture, Open the folder, Copy the command and Remove from the History."""

from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtCore import QItemSelectionModel, QUrl
from PySide6.QtGui import QGuiApplication, QImage
from pytestqt.qtbot import QtBot

from anima_merger.history.journal import append_entry, journal_file, load_journal
from anima_merger.jobs.events import JobEvent
from anima_merger.jobs.runner import JobOutcome, JobResult
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui import history_page as history_page_module
from anima_merger.ui.history_page import HistoryPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.viewmodel.history_state import remove_entries
from tests.unit.history_helpers import entry

from .conftest import MakeWindow


def journal(tmp_path: Path) -> Path:
    return journal_file(tmp_path / "datadir")  # ANIMA_MERGER_DATA_DIR of the e2e conftest


def history_page(window: MainWindow) -> HistoryPage:
    window.show_page("history")
    page = window.stack.currentWidget()
    assert isinstance(page, HistoryPage)
    return page


def wait_idle(qtbot: QtBot, page: HistoryPage) -> None:
    qtbot.waitUntil(lambda: not page.is_busy(), timeout=10_000)


def shown_ids(page: HistoryPage) -> list[str]:
    return [page.row_id(row) for row in range(page.table.rowCount())]


def opened_page(make_window: MakeWindow, qtbot: QtBot, **kwargs: object) -> HistoryPage:
    window = make_window(**kwargs)
    window.show()
    page = history_page(window)
    wait_idle(qtbot, page)
    return page


def select_rows(qtbot: QtBot, page: HistoryPage, *rows: int) -> None:
    """Select `rows` together, as with Ctrl+click."""
    page.table.clearSelection()
    flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
    for row in rows:
        page.table.selectionModel().select(page.table.model().index(row, 0), flags)
    wait_idle(qtbot, page)


def cell(page: HistoryPage, row: int, column: int) -> str:
    item = page.table.item(row, column)
    assert item is not None
    return item.text()


def test_an_empty_history_says_what_it_will_hold(make_window: MakeWindow, qtbot: QtBot) -> None:
    page = opened_page(make_window, qtbot)
    assert page.table.rowCount() == 0
    assert "recorded when they end" in page.message_label.text()
    assert not page.detail.open_button.isEnabled()
    assert not page.remove_button.isEnabled()


def test_the_entries_are_listed_newest_first_and_filtered(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    path = journal(tmp_path)
    failed = entry(2, outcome="failed", exit_code=1, error="disk full", outputs=())
    baked = entry(3, command="bake", args=("bake", "/m/x.safetensors"))
    for made in (entry(1), failed, baked):
        append_entry(path, made)
    page = opened_page(make_window, qtbot)
    assert shown_ids(page) == [baked.id, failed.id, entry(1).id]
    assert cell(page, 1, 4) == "disk full"

    bar = page.filter_bar
    bar.outcome_combo.setCurrentIndex(bar.outcome_combo.findData("failed"))
    assert shown_ids(page) == [failed.id]
    bar.outcome_combo.setCurrentIndex(0)
    bar.command_combo.setCurrentIndex(bar.command_combo.findData("bake"))
    assert shown_ids(page) == [baked.id]
    bar.command_combo.setCurrentIndex(0)
    bar.search_edit.setText("DISK")
    assert shown_ids(page) == [failed.id]
    bar.search_edit.setText("nothing like this")
    assert "No entry matches" in page.message_label.text()


def test_the_detail_shows_the_files_and_the_picture(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    picture = tmp_path / "image.png"
    image = QImage(64, 32, QImage.Format.Format_RGB32)
    image.fill(0xFF336699)
    assert image.save(str(picture))
    gone = tmp_path / "gone.safetensors"
    append_entry(
        journal(tmp_path),
        entry(
            1,
            command="generate",
            args=("generate", "--out", str(picture)),
            cwd=tmp_path,
            outputs=({"path": picture, "size": 10}, {"path": gone, "size": 5}),
        ),
    )
    page = opened_page(make_window, qtbot)
    select_rows(qtbot, page, 0)
    text = page.detail.text_label.text()
    assert str(picture) in text and "not there any more" in text
    qtbot.waitUntil(lambda: page.detail.has_picture(), timeout=10_000)

    page.table.clearSelection()
    wait_idle(qtbot, page)
    assert not page.detail.has_picture()
    assert page.detail.text_label.text() == ""


def test_open_the_folder_and_copy_the_command(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    out = tmp_path / "out.safetensors"
    out.write_bytes(b"x")
    append_entry(
        journal(tmp_path),
        entry(1, cwd=tmp_path, args=("merge", "--out", str(out)), outputs=({"path": out},)),
    )
    append_entry(journal(tmp_path), entry(2, args=("merge", "/m/a‮.safetensors")))
    opened: list[QUrl] = []
    page = opened_page(make_window, qtbot)

    def open_url(url: QUrl) -> bool:
        opened.append(url)
        return True

    page.detail.open_url = open_url

    select_rows(qtbot, page, 1)  # the oldest: entry 1
    page.detail.open_button.click()
    assert [url.toLocalFile() for url in opened] == [str(tmp_path)]
    page.detail.copy_button.click()
    assert QGuiApplication.clipboard().text() == f"anima-merger merge --out {out}"

    select_rows(qtbot, page, 0)  # an argument with a direction mark: not safe to paste
    assert not page.detail.copy_button.isEnabled()
    assert "terminal" in page.detail.copy_button.toolTip()


def test_removing_entries_asks_once_and_keeps_the_files(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    out = tmp_path / "out.safetensors"
    out.write_bytes(b"x")
    path = journal(tmp_path)
    for number in (1, 2, 3):
        append_entry(path, entry(number, outputs=({"path": out},)))
    questions: list[str] = []
    answers = [False, True]
    page = opened_page(make_window, qtbot)

    def confirm(text: str) -> bool:
        questions.append(text)
        return answers.pop(0)

    page.confirm = confirm

    select_rows(qtbot, page, 0, 2)
    assert page.remove_button.isEnabled()
    page.remove_button.click()  # refused: nothing changes
    wait_idle(qtbot, page)
    assert len(load_journal(path).entries) == 3
    page.remove_button.click()
    wait_idle(qtbot, page)

    assert len(questions) == 2
    assert "2 entries" in questions[0] and "files are not touched" in questions[0]
    assert shown_ids(page) == [entry(2).id]
    assert load_journal(path).entries == (entry(2, outputs=({"path": out},)),)
    assert out.read_bytes() == b"x"


def test_damaged_lines_are_counted_under_the_list(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    path = journal(tmp_path)
    append_entry(path, entry(1))
    with path.open("a", encoding="utf-8") as handle:
        handle.write("garbage\n")
    page = opened_page(make_window, qtbot)
    assert "could not be read" in page.note_label.text()


def _recording_run(path: Path) -> Callable[..., JobResult]:
    def run(
        spec: JobSpec, *, on_event: Callable[[JobEvent], None], cancel: Callable[[], bool]
    ) -> JobResult:
        append_entry(path, entry(9))  # what the real command does when it ends
        return JobResult(JobOutcome.FINISHED, 0, ())

    return run


def test_a_job_that_ends_refreshes_the_list(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    path = journal(tmp_path)
    append_entry(path, entry(1))
    page = opened_page(make_window, qtbot, run=_recording_run(path))
    assert shown_ids(page) == [entry(1).id]
    page._worker.submit(JobSpec("merge", ("merge", "--check")))
    qtbot.waitUntil(lambda: shown_ids(page) == [entry(9).id, entry(1).id], timeout=10_000)


def test_the_refresh_button_reads_the_journal_again(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    page = opened_page(make_window, qtbot)
    append_entry(journal(tmp_path), entry(1))
    page.refresh_button.click()
    wait_idle(qtbot, page)
    assert shown_ids(page) == [entry(1).id]


def test_a_history_that_cannot_be_read_says_what_to_do(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    journal(tmp_path).mkdir(parents=True)  # a folder where the file should be
    page = opened_page(make_window, qtbot)
    assert "could not be read" in page.message_label.text()
    assert "regular file" in page.message_label.text()
    assert page.error_help.isVisibleTo(page)


def test_a_refresh_keeps_every_selected_entry(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    path = journal(tmp_path)
    for number in (1, 2, 3):
        append_entry(path, entry(number))
    page = opened_page(make_window, qtbot)
    select_rows(qtbot, page, 0, 2)
    append_entry(path, entry(4))
    page.refresh_button.click()
    wait_idle(qtbot, page)
    assert page.selected_ids() == (entry(3).id, entry(1).id)


def test_a_removal_that_fails_half_way_shows_the_list_as_it_is(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = journal(tmp_path)
    for number in (1, 2, 3):
        append_entry(path, entry(number))

    def half_way(journal_path: Path, ids: tuple[str, ...]) -> None:
        remove_entries(journal_path, ids[:1])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(history_page_module, "remove_entries", half_way)
    page = opened_page(make_window, qtbot)
    page.confirm = lambda _text: True
    select_rows(qtbot, page, 0, 2)
    page.remove_button.click()
    qtbot.waitUntil(lambda: shown_ids(page) == [entry(2).id, entry(1).id], timeout=10_000)
    wait_idle(qtbot, page)
    assert "could not be removed" in page.message_label.text()
    assert "No space left" in page.message_label.text()


def test_an_error_without_text_still_says_what_it_was() -> None:
    assert "OSError" in history_page_module._problem(OSError())
