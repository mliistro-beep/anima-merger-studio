"""Stopping the jobs: a window that cannot close yet, quitting without a close event, Ctrl+C."""

import argparse
import signal
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from anima_merger.about.notice import accept_notice
from anima_merger.jobs.events import JobEvent
from anima_merger.jobs.queue import JobSnapshot
from anima_merger.jobs.runner import JobOutcome, JobResult
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui import job_worker
from anima_merger.ui.interrupt import INTERRUPT_CHECK_MS, install_interrupt_handler
from anima_merger.ui.job_worker import JobWorker, WorkerClosed
from anima_merger.ui.main_window import STILL_STOPPING_TEXT, MainWindow, close_question_text

from . import fakes
from .conftest import MakeWindow
from .test_close_and_settings import TIMEOUT_MS, start_long_job


@pytest.fixture
def stubborn() -> Iterator[tuple[Callable[..., JobResult], threading.Event, threading.Event]]:
    """A `run` that ignores the cancel request until `release` is set."""
    release, started = threading.Event(), threading.Event()

    def run(
        spec: JobSpec, *, on_event: Callable[[JobEvent], None], cancel: Callable[[], bool]
    ) -> JobResult:
        started.set()
        release.wait(30)
        return JobResult(JobOutcome.CANCELLED, None, ())

    yield run, release, started
    release.set()  # never leave the job thread running, whatever the test did


def test_a_job_that_does_not_stop_in_time_keeps_the_window_open_and_says_why(
    make_window: MakeWindow,
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    stubborn: tuple[Callable[..., JobResult], threading.Event, threading.Event],
) -> None:
    run, release, started = stubborn
    monkeypatch.setattr(job_worker, "SHUTDOWN_WAIT_MS", 200)
    notices: list[str] = []
    window = make_window(run, notify=notices.append)
    window.show()
    window.worker.submit(JobSpec("slow", ("convert",)))
    qtbot.waitUntil(started.is_set, timeout=TIMEOUT_MS)

    window.close()

    assert window.isVisible()
    assert notices == [STILL_STOPPING_TEXT]
    assert window.status_label.text() == STILL_STOPPING_TEXT
    assert QApplication.overrideCursor() is None
    release.set()
    qtbot.waitUntil(lambda: not window.worker.is_busy(), timeout=TIMEOUT_MS)
    window.close()
    assert not window.isVisible()
    assert notices == [STILL_STOPPING_TEXT]  # nothing more to say the second time


def test_the_still_stopping_text_says_what_is_going_on_and_what_to_do() -> None:
    assert "still stopping" in STILL_STOPPING_TEXT
    assert "close the window again" in STILL_STOPPING_TEXT.lower()


def test_a_stopping_state_is_shown_while_the_window_waits(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(fakes.run_script(fakes.LONG))
    window.show()
    start_long_job(window, qtbot, tmp_path / "pid")
    seen: list[tuple[str, object]] = []
    real = window.worker.shutdown

    def spy() -> bool:
        cursor = QApplication.overrideCursor()
        seen.append((window.status_label.text(), None if cursor is None else cursor.shape()))
        return real()

    window.worker.shutdown = spy  # type: ignore[method-assign]

    window.close()

    assert seen == [("Stopping jobs...", Qt.CursorShape.WaitCursor)]
    assert QApplication.overrideCursor() is None
    assert window.status_label.text() == ""


def test_an_idle_window_closes_without_a_stopping_state(make_window: MakeWindow) -> None:
    window = make_window()
    window.show()
    cursors: list[object] = []
    real = window.worker.shutdown

    def spy() -> bool:
        cursors.append(QApplication.overrideCursor())
        return real()

    window.worker.shutdown = spy  # type: ignore[method-assign]

    window.close()

    assert cursors == [None]
    assert window.status_label.text() == ""


def test_close_question_has_the_same_two_sentences_for_one_job_and_for_many() -> None:
    one, many = close_question_text(1), close_question_text(3)

    assert one.replace("1", "N") == many.replace("3", "N")
    assert "(1 now)" in one and "(3 now)" in many
    assert "cancel" in one and "Close the window" in one


def test_a_job_cannot_be_added_after_the_shutdown(qtbot: QtBot) -> None:
    worker = JobWorker(run=fakes.run_script(fakes.QUICK))
    assert worker.shutdown() is True

    with pytest.raises(WorkerClosed, match="closing"):
        worker.submit(JobSpec("late", ("convert",)))

    assert worker.queue.snapshots() == ()
    assert not worker.is_busy()


def test_shutting_down_twice_is_harmless(make_window: MakeWindow) -> None:
    worker = make_window().worker

    assert worker.shutdown() is True
    assert worker.shutdown() is True


def test_quitting_the_app_stops_the_jobs_without_a_close_event(
    qtbot: QtBot, tmp_path: Path, store: QSettings
) -> None:
    from anima_merger.main import create_window, stop_jobs_on_quit

    worker = JobWorker(run=fakes.run_script(fakes.LONG))
    window = create_window(store, worker)
    qtbot.addWidget(window)
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    stop_jobs_on_quit(app, worker)
    outcomes: list[JobSnapshot] = []
    worker.outcome.connect(outcomes.append)
    pid = start_long_job(window, qtbot, tmp_path / "pid")

    app.aboutToQuit.emit()

    assert fakes.process_is_gone(pid)
    assert not worker.is_busy()
    assert [o.status.value for o in outcomes] == ["cancelled"]
    app.aboutToQuit.emit()  # a second time: nothing left to do, no error


def test_ctrl_c_in_the_terminal_asks_the_app_to_quit_and_python_gets_control(
    qtbot: QtBot,
) -> None:
    quits: list[str] = []
    previous = signal.getsignal(signal.SIGINT)
    timer = None
    try:
        timer = install_interrupt_handler(lambda: quits.append("quit"))
        assert timer.isActive()
        assert timer.interval() == INTERRUPT_CHECK_MS

        signal.raise_signal(signal.SIGINT)
        qtbot.wait(2 * INTERRUPT_CHECK_MS)  # the event loop runs: Python can run the handler
    finally:
        signal.signal(signal.SIGINT, previous)
        if timer is not None:
            timer.stop()

    assert quits == ["quit"]


def test_the_gui_command_connects_quit_and_ctrl_c(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, store: QSettings, settings_path: Path
) -> None:
    from anima_merger import main as gui_main

    calls: list[str] = []
    monkeypatch.setattr(QApplication, "exec", lambda *_args: 0)
    accept_notice(settings_path)  # the notice was accepted at an earlier start
    monkeypatch.setattr(
        gui_main,
        "stop_jobs_on_quit",
        lambda app, worker: calls.append("quit"),
    )
    timers: list[QTimer] = []

    def fake_install(quit_app: Callable[[], None]) -> QTimer:
        calls.append("sigint")
        timers.append(QTimer())
        return timers[0]

    monkeypatch.setattr(gui_main, "install_interrupt_handler", fake_install)
    before = set(QApplication.topLevelWidgets())

    assert gui_main.run_gui(argparse.Namespace(command="gui")) == 0

    assert calls == ["quit", "sigint"]
    for widget in QApplication.topLevelWidgets():
        if widget not in before and isinstance(widget, MainWindow):
            widget.close()
