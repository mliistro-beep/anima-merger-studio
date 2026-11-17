"""The parts every operation page shares: the background call, the debounced check, the job
tracker, the run buttons, the problem list and the command view."""

import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QPushButton
from pytestqt.qtbot import QtBot

from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.background_call import BackgroundCall, wait_for_calls
from anima_merger.ui.debounced_check import DebouncedCheck
from anima_merger.ui.job_tracker import BUSY_TIP, JobEnd, JobTracker, RunButton, set_run_state
from anima_merger.ui.job_worker import JobWorker, WorkerClosed
from anima_merger.ui.widgets.command_view import CommandView
from anima_merger.ui.widgets.problem_list import TODO_HEADING, ProblemList

from .helpers import wait_until
from .merge_helpers import FakeMerge

# -- BackgroundCall -----------------------------------------------------------------------------


def results_of(call: BackgroundCall) -> list[object]:
    seen: list[object] = []
    call.done.connect(seen.append)
    return seen


def test_a_call_gives_its_result_to_the_window_thread(qtbot: QtBot) -> None:
    call = BackgroundCall()
    seen = results_of(call)
    threads: list[threading.Thread] = []

    def work() -> int:
        threads.append(threading.current_thread())
        return 7

    call.start(work)
    assert call.is_running()
    wait_until(lambda: bool(seen))

    assert seen == [7] and not call.is_running()
    assert threads[0] is not threading.main_thread() and threads[0].daemon


@pytest.mark.parametrize("failure", [RuntimeError("boom"), SystemExit(3)])
def test_whatever_a_call_raises_is_its_result(qtbot: QtBot, failure: BaseException) -> None:
    call = BackgroundCall()
    seen = results_of(call)

    def work() -> None:
        raise failure

    call.start(work)
    wait_until(lambda: bool(seen))

    assert seen == [failure]


def test_only_the_latest_call_answers_and_forget_drops_the_answer(qtbot: QtBot) -> None:
    call = BackgroundCall()
    seen = results_of(call)
    release = threading.Event()

    call.start(lambda: release.wait(10) and "old")
    call.start(lambda: "new")
    wait_until(lambda: bool(seen))
    release.set()
    assert wait_for_calls(5000)
    QApplication.processEvents()
    assert seen == ["new"]

    call.start(lambda: "dropped")
    call.forget()
    assert not call.is_running()
    assert wait_for_calls(5000)
    QApplication.processEvents()
    assert seen == ["new"]


# -- DebouncedCheck -----------------------------------------------------------------------------


def test_many_changes_make_one_check_for_the_last_form(qtbot: QtBot) -> None:
    state = {"value": 0}
    computed: list[tuple[int, bool]] = []

    def compute(snapshot: object) -> object:
        computed.append((int(str(snapshot)), threading.current_thread() is threading.main_thread()))
        return f"answer {snapshot}"

    check = DebouncedCheck(lambda: state["value"], compute, delay_ms=30)
    answers: list[object] = []
    check.answered.connect(answers.append)

    for value in (1, 2, 3):
        state["value"] = value
        check.invalidate()
        assert not check.ready() and not check.is_idle()
    wait_until(lambda: check.ready())

    assert computed == [(3, False)] and answers == ["answer 3"] and check.is_idle()


def test_an_answer_for_an_older_form_is_dropped_and_asked_again(qtbot: QtBot) -> None:
    state = {"value": 1}
    gate = threading.Event()
    seen: list[int] = []

    def compute(snapshot: object) -> object:
        seen.append(int(str(snapshot)))
        if len(seen) == 1:
            gate.wait(10)
        return snapshot

    check = DebouncedCheck(lambda: state["value"], compute, delay_ms=10)
    answers: list[object] = []
    check.answered.connect(answers.append)
    check.invalidate()
    wait_until(lambda: bool(seen))

    state["value"] = 2  # moves without telling: the check still catches it
    gate.set()
    wait_until(lambda: check.ready())

    assert seen == [1, 2] and answers == [2]


def test_a_check_that_raises_is_a_failure_not_an_answer(qtbot: QtBot) -> None:
    def compute(snapshot: object) -> object:
        raise ValueError("odd")

    check = DebouncedCheck(lambda: 0, compute, delay_ms=10)
    failures: list[object] = []
    check.failed.connect(failures.append)
    check.invalidate()
    wait_until(lambda: bool(failures))

    assert isinstance(failures[0], ValueError) and not check.ready()


# -- run buttons, problem list, command view ----------------------------------------------------


def test_the_run_buttons_follow_busy_and_blocker_with_a_reason(qtbot: QtBot) -> None:
    check, start = QPushButton("Check"), QPushButton("Start")
    buttons = (RunButton(check, "checks"), RunButton(start, "starts"))

    set_run_state(buttons, busy=False, blocker=None)
    assert check.isEnabled() and start.isEnabled()
    assert (check.toolTip(), start.toolTip()) == ("checks", "starts")
    set_run_state(buttons, busy=False, blocker="Fix the list.")
    assert not check.isEnabled() and start.toolTip() == "Fix the list."
    set_run_state(buttons, busy=True, blocker="Fix the list.")
    assert not start.isEnabled() and start.toolTip() == BUSY_TIP


def test_the_problem_list_shows_a_heading_and_one_line_each(qtbot: QtBot) -> None:
    problems = ProblemList()

    problems.set_problems(["one", "<b>two</b>"])
    assert problems.text() == f"{TODO_HEADING}\n- one\n- <b>two</b>"
    problems.set_problems([])
    assert problems.text() == ""


def test_the_command_view_shows_copies_and_clears(qtbot: QtBot) -> None:
    view = CommandView()
    qtbot.addWidget(view)
    view.show()
    assert not view.copy_button.isVisible()

    view.show_command(("merge", "--method=slerp"))
    view.copy_button.click()

    assert "merge --method=slerp" in view.text()
    assert QApplication.clipboard().text() == view.text()
    view.show_command(("merge", "--out=a\x1bb"))  # a control character: shown, not copyable
    assert not view.copy_button.isEnabled() and "<U+001B>" in view.text()
    view.clear()
    assert view.text() == "" and not view.copy_button.isVisible()


# -- JobTracker ---------------------------------------------------------------------------------


def test_the_tracker_collects_the_lines_and_hands_back_the_context(
    qtbot: QtBot, tmp_path: Path
) -> None:
    fake = FakeMerge()
    fake.check_lines = ["one", "two"]
    worker = JobWorker(run=fake)
    tracker = JobTracker(worker)
    lines: list[tuple[str, object]] = []
    ends: list[JobEnd] = []
    busy: list[bool] = []
    tracker.lines_added.connect(lambda kind, new: lines.append((kind, new)))
    tracker.ended.connect(ends.append)
    tracker.busy_changed.connect(busy.append)
    spec = JobSpec("A check", ("merge", "--check"))
    try:
        tracker.submit("check", spec, context=tmp_path)
        assert tracker.is_busy()
        wait_until(lambda: bool(ends))
    finally:
        worker.shutdown()

    end = ends[0]
    assert (end.kind, end.spec, end.context, end.lines) == ("check", spec, tmp_path, ("one", "two"))
    assert [text for _, new in lines for text in new] == ["one", "two"]  # type: ignore[attr-defined]
    assert busy == [True, False] and not tracker.is_busy()


def test_the_tracker_ignores_the_jobs_of_others_and_passes_a_closed_worker_on(
    qtbot: QtBot,
) -> None:
    worker = JobWorker(run=FakeMerge())
    tracker = JobTracker(worker)
    ends: list[JobEnd] = []
    tracker.ended.connect(ends.append)
    other = worker.submit(JobSpec("Not ours", ("merge", "--check")))  # another page's job
    wait_until(lambda: worker.queue.snapshots()[0].ended)
    QApplication.processEvents()

    worker.shutdown()
    with pytest.raises(WorkerClosed):
        tracker.submit("start", JobSpec("Late", ("merge",)))

    assert ends == [] and other.job_id == 1 and not tracker.is_busy()
