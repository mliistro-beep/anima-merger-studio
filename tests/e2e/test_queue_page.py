"""The Queue page with fake children: a job to its end, cancel, copy, and a flood."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QProgressBar, QTableWidget
from pytestqt.qtbot import QtBot

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.job_worker import JobWorker
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.queue_page import MAX_LOG_LINES

from . import fakes
from .conftest import MakeWindow

TIMEOUT_MS = 20_000


def cell(table: QTableWidget, row: int, column: int) -> str:
    item = table.item(row, column)
    assert item is not None
    return item.text()


def bar_at(table: QTableWidget, row: int) -> QProgressBar:
    bar = table.cellWidget(row, 3)
    assert isinstance(bar, QProgressBar)
    return bar


def rows(window: MainWindow) -> list[tuple[str, str, str]]:
    table = window.queue_page.table
    return [
        (cell(table, row, 1), cell(table, row, 2), cell(table, row, 4))
        for row in range(table.rowCount())
    ]


def wait_for(qtbot: QtBot, condition: object, timeout_ms: int = TIMEOUT_MS) -> None:
    qtbot.waitUntil(condition, timeout=timeout_ms)  # type: ignore[arg-type]


def collect_outcomes(window: MainWindow) -> list[JobSnapshot]:
    outcomes: list[JobSnapshot] = []
    window.worker.outcome.connect(outcomes.append)
    return outcomes


def test_a_job_runs_to_the_end_and_the_page_shows_it(make_window: MakeWindow, qtbot: QtBot) -> None:
    window = make_window(fakes.run_script(fakes.QUICK))
    window.show_page("queue")
    outcomes = collect_outcomes(window)

    window.worker.submit(JobSpec("Convert a model", ("convert",)))
    wait_for(qtbot, lambda: len(outcomes) == 1)

    assert outcomes[0].status is JobStatus.FINISHED
    ((label, status, text),) = rows(window)
    assert (label, status) == ("Convert a model", "Finished")
    assert text == "Working: 5 / 5"
    assert bar_at(window.queue_page.table, 0).value() == 1000
    window.queue_page.table.selectRow(0)
    assert "hello from the child" in window.queue_page.log_view.text()
    assert not window.worker.is_busy()


def test_bytes_are_shown_in_words_a_person_reads(make_window: MakeWindow, qtbot: QtBot) -> None:
    window = make_window(fakes.run_script(fakes.BYTES))
    outcomes = collect_outcomes(window)

    window.worker.submit(JobSpec("Bake", ("bake",)))
    wait_for(qtbot, lambda: len(outcomes) == 1)

    assert rows(window)[0][2] == "Writing: 1.2 GB / 4.2 GB"


def test_a_failed_job_shows_why_and_what_to_do(make_window: MakeWindow, qtbot: QtBot) -> None:
    window = make_window(fakes.run_script(fakes.FAILING))
    outcomes = collect_outcomes(window)

    window.worker.submit(JobSpec("Merge", ("merge",)))
    wait_for(qtbot, lambda: len(outcomes) == 1)
    window.queue_page.table.selectRow(0)

    assert outcomes[0].status is JobStatus.FAILED
    assert rows(window)[0][1] == "Failed"
    assert "the file is damaged" in window.queue_page.log_view.text()
    assert "exit code 1" in window.queue_page.detail_label.text()


def test_jobs_run_one_at_a_time_in_order(make_window: MakeWindow, qtbot: QtBot) -> None:
    window = make_window(fakes.run_script(fakes.QUICK))
    outcomes = collect_outcomes(window)

    for name in ("first", "second", "third"):
        window.worker.submit(JobSpec(name, ("convert",)))
    wait_for(qtbot, lambda: len(outcomes) == 3)

    assert [o.label for o in outcomes] == ["first", "second", "third"]
    assert all(o.status is JobStatus.FINISHED for o in outcomes)


def test_remove_finished_drops_only_the_ended_jobs(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(fakes.run_script(fakes.LONG))
    outcomes = collect_outcomes(window)
    pid_file = tmp_path / "pid"
    window.worker.submit(JobSpec("long", ("convert", str(pid_file))))
    wait_for(qtbot, lambda: fakes.read_pid(pid_file) is not None)
    window.worker.submit(JobSpec("waiting", ("convert", str(tmp_path / "pid2"))))
    window.worker.cancel(2)
    assert window.queue_page.remove_button.isEnabled()

    window.queue_page.remove_button.click()

    assert [r[0] for r in rows(window)] == ["long"]
    assert not window.queue_page.remove_button.isEnabled()
    assert [o.label for o in outcomes] == ["waiting"]


def test_the_cancel_button_stops_a_long_job_and_the_child_is_gone(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(fakes.run_script(fakes.LONG))
    window.show_page("queue")
    outcomes = collect_outcomes(window)
    pid_file = tmp_path / "pid"

    window.worker.submit(JobSpec("long", ("convert", str(pid_file))))
    wait_for(qtbot, lambda: fakes.read_pid(pid_file) is not None)
    window.queue_page.table.selectRow(0)
    wait_for(qtbot, lambda: rows(window)[0][1] == "Running")
    pid = fakes.read_pid(pid_file)
    assert pid is not None and not fakes.process_is_gone(pid)
    assert window.queue_page.cancel_button.isEnabled()

    window.queue_page.cancel_button.click()
    wait_for(qtbot, lambda: len(outcomes) == 1)

    assert outcomes[0].status is JobStatus.CANCELLED
    assert rows(window)[0][1] == "Cancelled"
    assert fakes.process_is_gone(pid)
    assert not window.queue_page.cancel_button.isEnabled()
    assert not window.worker.is_busy()


def test_a_waiting_job_is_cancelled_at_once_and_the_next_one_still_runs(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(fakes.run_script(fakes.LONG))
    outcomes = collect_outcomes(window)
    first, second = tmp_path / "pid1", tmp_path / "pid2"
    window.worker.submit(JobSpec("first", ("convert", str(first))))
    window.worker.submit(JobSpec("second", ("convert", str(second))))
    wait_for(qtbot, lambda: fakes.read_pid(first) is not None)

    window.worker.cancel(2)

    assert [o.label for o in outcomes] == ["second"]
    assert rows(window)[1][1] == "Cancelled"
    assert fakes.read_pid(second) is None  # it never started
    window.worker.cancel(1)
    wait_for(qtbot, lambda: len(outcomes) == 2)
    assert [o.label for o in outcomes] == ["second", "first"]


def test_copy_command_puts_the_equivalent_command_on_the_clipboard(
    make_window: MakeWindow, qtbot: QtBot
) -> None:
    window = make_window(fakes.run_script(fakes.QUICK))
    outcomes = collect_outcomes(window)
    window.worker.submit(JobSpec("Convert", ("convert", "--out=/x/out file.safetensors")))
    wait_for(qtbot, lambda: len(outcomes) == 1)
    window.queue_page.table.selectRow(0)

    assert window.queue_page.copy_button.isEnabled()
    window.queue_page.copy_button.click()

    assert QApplication.clipboard().text() == "anima-merger convert '--out=/x/out file.safetensors'"


def test_copy_command_is_disabled_with_a_reason_when_it_is_not_safe_to_paste(
    make_window: MakeWindow, qtbot: QtBot
) -> None:
    window = make_window(fakes.run_script(fakes.QUICK))
    outcomes = collect_outcomes(window)
    window.worker.submit(JobSpec("Convert", ("convert", "bad\nname")))
    wait_for(qtbot, lambda: len(outcomes) == 1)
    window.queue_page.table.selectRow(0)

    button = window.queue_page.copy_button
    assert not button.isEnabled()
    assert "cannot be copied safely" in button.toolTip()


def test_the_buttons_explain_themselves_when_no_job_is_selected(make_window: MakeWindow) -> None:
    page = make_window().queue_page

    for button in (page.cancel_button, page.copy_button, page.remove_button):
        assert not button.isEnabled()
        assert button.toolTip()
    assert "Select a job" in page.copy_button.toolTip()
    assert "No jobs yet" in page.empty_label.text()
    assert not page.empty_label.isHidden()


def test_a_flood_of_output_does_not_block_the_window(make_window: MakeWindow, qtbot: QtBot) -> None:
    window = make_window(fakes.run_script(fakes.FLOOD))
    window.show_page("queue")
    window.show()
    outcomes = collect_outcomes(window)
    refreshes: list[int] = []  # one entry per tick of the refresh timer
    window.worker._timer.timeout.connect(lambda: refreshes.append(1))
    updates: list[int] = []  # one entry per update that reached the window
    window.worker.snapshots_changed.connect(lambda _snaps: updates.append(1))
    line_batches: list[int] = []
    window.worker.lines_added.connect(lambda _id, lines: line_batches.append(len(lines)))

    window.worker.submit(JobSpec("flood", ("convert",)))
    window.queue_page.table.selectRow(0)
    wait_for(qtbot, lambda: len(outcomes) == 1, 120_000)

    assert outcomes[0].status is JobStatus.FINISHED
    # 150000 progress events and 150000 lines reached the window in at most one update and one
    # batch of lines per timer tick (+ the final refresh when the job ended and the outcome)
    assert len(refreshes) > 0
    assert len(updates) <= len(refreshes) + 3
    assert len(line_batches) <= len(refreshes) + 3
    assert sum(line_batches) < 2 * 150_000  # never more lines than the child wrote
    # the log is capped, and says that lines were left out
    page = window.queue_page
    assert page.log_view.text_edit.document().blockCount() <= MAX_LOG_LINES + 1
    assert "line 149999" in page.log_view.text()
    assert "lines were not shown here" in "\n".join(page.job_log(1))
    assert rows(window)[0][2] == "Flood: 149999 / 150000"


def test_the_refresh_interval_decides_how_often_the_window_is_updated(
    qtbot: QtBot,
) -> None:
    worker = JobWorker(run=fakes.run_script(fakes.QUICK), refresh_ms=7)

    assert worker._timer.interval() == 7


def test_a_job_that_the_app_cannot_run_ends_as_failed_not_as_running(
    make_window: MakeWindow, qtbot: QtBot
) -> None:
    def broken(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("bug")

    window = make_window(broken)
    outcomes = collect_outcomes(window)

    window.worker.submit(JobSpec("x", ("convert",)))
    wait_for(qtbot, lambda: len(outcomes) == 1)

    assert outcomes[0].status is JobStatus.FAILED
    assert "error in the app" in " ".join(outcomes[0].error_lines)
    assert not window.worker.is_busy()


def test_the_progress_bar_is_a_busy_indicator_before_the_first_report(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(fakes.run_script(fakes.LONG))
    window.worker.submit(JobSpec("long", ("convert", str(tmp_path / "pid"))))
    wait_for(qtbot, lambda: rows(window) != [])

    bar = bar_at(window.queue_page.table, 0)

    assert (bar.minimum(), bar.maximum()) in {(0, 0), (0, 1000)}
    window.worker.cancel(1)
    wait_for(qtbot, lambda: not window.worker.is_busy())


def test_nothing_runs_without_jobs(make_window: MakeWindow) -> None:
    window = make_window()

    assert not window.worker.is_busy()
    assert window.queue_page.table.rowCount() == 0


def test_lines_of_a_job_that_is_not_in_the_queue_are_ignored(make_window: MakeWindow) -> None:
    page = make_window().queue_page

    page._worker.lines_added.emit(99, ("ghost line",))

    assert page.job_log(99) == ()
    assert page._logs == {}


def test_the_progress_bar_shows_only_the_percentage_and_the_words_have_a_column(
    make_window: MakeWindow, qtbot: QtBot
) -> None:
    window = make_window(fakes.run_script(fakes.BYTES))
    outcomes = collect_outcomes(window)

    window.worker.submit(JobSpec("Bake", ("bake",)))
    wait_for(qtbot, lambda: len(outcomes) == 1)

    table = window.queue_page.table
    header = table.horizontalHeaderItem(4)
    assert header is not None and header.text() == "Details"
    assert bar_at(table, 0).format() == "%p%"
    assert cell(table, 0, 4) == "Writing: 1.2 GB / 4.2 GB"


def test_every_label_that_shows_data_is_plain_text(make_window: MakeWindow, qtbot: QtBot) -> None:
    window = make_window(fakes.run_script(fakes.FAILING))
    outcomes = collect_outcomes(window)
    window.worker.submit(JobSpec("<b>x</b>", ("convert", "<i>y</i>")))
    wait_for(qtbot, lambda: len(outcomes) == 1)
    window.queue_page.table.selectRow(0)
    labels: list[QLabel] = []
    for index in range(window.stack.count()):
        page = window.stack.widget(index)
        assert page is not None
        labels.extend(page.findChildren(QLabel))

    assert labels
    assert all(label.textFormat() == Qt.TextFormat.PlainText for label in labels)
    assert window.queue_page.detail_label.text() != ""


def test_a_job_name_with_markup_is_shown_as_it_is(make_window: MakeWindow, qtbot: QtBot) -> None:
    window = make_window(fakes.run_script(fakes.QUICK))
    outcomes = collect_outcomes(window)

    window.worker.submit(JobSpec("<b>x</b>", ("convert",)))
    wait_for(qtbot, lambda: len(outcomes) == 1)

    assert cell(window.queue_page.table, 0, 1) == "<b>x</b>"


def test_a_new_job_is_selected_so_its_log_shows_and_cancel_works(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(fakes.run_script(fakes.LONG))
    outcomes = collect_outcomes(window)
    pid_file = tmp_path / "pid"

    window.worker.submit(JobSpec("long", ("convert", str(pid_file))))
    wait_for(qtbot, lambda: fakes.read_pid(pid_file) is not None)

    selected = window.queue_page.selected_job()
    assert selected is not None and selected.label == "long"
    wait_for(qtbot, lambda: "started" in window.queue_page.log_view.text())
    assert window.queue_page.cancel_button.isEnabled()
    window.queue_page.cancel_button.click()
    wait_for(qtbot, lambda: len(outcomes) == 1)


def test_a_new_job_does_not_take_the_selection_from_a_running_or_waiting_job(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(fakes.run_script(fakes.LONG))
    pid_file = tmp_path / "pid"
    window.worker.submit(JobSpec("first", ("convert", str(pid_file))))
    wait_for(qtbot, lambda: fakes.read_pid(pid_file) is not None)
    window.worker.submit(JobSpec("second", ("convert", str(tmp_path / "pid2"))))
    window.queue_page.table.selectRow(1)  # the user picks the waiting one
    assert window.queue_page.selected_job() is not None

    window.worker.submit(JobSpec("third", ("convert", str(tmp_path / "pid3"))))

    selected = window.queue_page.selected_job()
    assert selected is not None and selected.label == "second"
    window.worker.shutdown()


def test_a_new_job_replaces_the_selection_of_a_job_that_ended(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(fakes.run_script(fakes.QUICK))
    outcomes = collect_outcomes(window)
    window.worker.submit(JobSpec("one", ("convert",)))
    wait_for(qtbot, lambda: len(outcomes) == 1)
    window.queue_page.table.selectRow(0)

    window.worker.submit(JobSpec("two", ("convert",)))

    selected = window.queue_page.selected_job()
    assert selected is not None and selected.label == "two"
    wait_for(qtbot, lambda: len(outcomes) == 2)


def test_selecting_nothing_leaves_the_selection_as_it_is(
    make_window: MakeWindow, qtbot: QtBot
) -> None:
    window = make_window(fakes.run_script(fakes.QUICK))
    outcomes = collect_outcomes(window)
    window.worker.submit(JobSpec("one", ("convert",)))
    wait_for(qtbot, lambda: len(outcomes) == 1)
    window.queue_page.table.selectRow(0)

    window.queue_page._select(None)  # what a list change without a new job asks for

    selected = window.queue_page.selected_job()
    assert selected is not None and selected.label == "one"
