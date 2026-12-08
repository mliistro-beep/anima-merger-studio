"""The job runner, driven with small real child processes (our own interpreter)."""

import time
from pathlib import Path

import pytest

from anima_merger.jobs.events import (
    ExitEvent,
    JobEvent,
    LineEvent,
    ProgressEvent,
    RawLineEvent,
)
from anima_merger.jobs.runner import JobOutcome, run_command, run_job
from anima_merger.jobs.spec import JobSpec
from tests.synthetic import write_checkpoint
from tests.unit.jobs_helpers import GRACE_S, Recorder, command, wait_dead

_command = command
_wait_dead = wait_dead


EVENTS_CHILD = r"""
import json, sys
def event(**fields):
    print(json.dumps({"v": 1, **fields}), flush=True)
event(type="line", stream="out", text="hi")
event(type="progress", phase="p", done=1, total=2, unit="items")
print("not json", flush=True)
print("Traceback (most recent call last):", file=sys.stderr, flush=True)
event(type="exit", code=0)
"""


def test_events_and_raw_lines_reach_the_callback_and_the_job_finishes() -> None:
    seen = Recorder()

    result = run_command(_command(EVENTS_CHILD), on_event=seen)

    assert result.outcome is JobOutcome.FINISHED
    assert result.exit_code == 0
    assert result.error_lines == ()
    assert LineEvent(stream="out", text="hi") in seen.events
    assert ProgressEvent(phase="p", done=1, total=2) in seen.events
    assert RawLineEvent(stream="out", text="not json") in seen.events
    assert RawLineEvent(stream="err", text="Traceback (most recent call last):") in seen.events
    assert seen.events.count(ExitEvent(code=0)) == 1


def test_a_child_that_fails_gives_its_last_error_lines() -> None:
    code = "import sys\nfor i in range(30): print(f'err {i}', file=sys.stderr)\nsys.exit(3)"
    seen = Recorder()

    result = run_command(_command(code), on_event=seen)

    assert result.outcome is JobOutcome.FAILED
    assert result.exit_code == 3
    assert result.error_lines[-1] == "err 29"
    assert len(result.error_lines) == 10
    assert result.error_lines[0] == "err 20"


def test_error_lines_also_come_from_line_events_on_err() -> None:
    code = (
        "import json, sys\n"
        "print(json.dumps({'v': 1, 'type': 'line', 'stream': 'err', 'text': 'anima-merger: "
        "error: no'}), flush=True)\n"
        "print(json.dumps({'v': 1, 'type': 'line', 'stream': 'out', 'text': 'fine'}), flush=True)\n"
        "sys.exit(1)"
    )

    result = run_command(_command(code), on_event=Recorder())

    assert result.outcome is JobOutcome.FAILED
    assert result.error_lines == ("anima-merger: error: no",)


def test_exit_code_130_without_a_cancel_request_is_cancelled() -> None:
    result = run_command(_command("import sys; sys.exit(130)"), on_event=Recorder())

    assert (result.outcome, result.exit_code) == (JobOutcome.CANCELLED, 130)


def test_a_child_killed_by_a_signal_on_its_own_is_failed_with_its_negative_code() -> None:
    code = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"

    result = run_command(_command(code), on_event=Recorder())

    assert (result.outcome, result.exit_code) == (JobOutcome.FAILED, -9)


READY_THEN_WAIT = (
    "import signal, sys, time\n"
    "def stop(*_): print('got sigint', flush=True); sys.exit(130)\n"
    "signal.signal(signal.SIGINT, stop)\n"
    "print('ready', flush=True)\n"
    "time.sleep(60)\n"
)


def test_cancel_sends_sigint_to_a_long_running_child() -> None:
    seen = Recorder()
    started = time.monotonic()

    result = run_command(
        _command(READY_THEN_WAIT),
        on_event=seen,
        cancel=lambda: "ready" in seen.texts("out"),
        grace_s=GRACE_S,
    )

    assert result.outcome is JobOutcome.CANCELLED
    assert result.exit_code == 130
    assert "got sigint" in seen.texts("out")  # it was asked, not killed
    assert time.monotonic() - started < 60


def test_a_child_that_ignores_sigint_is_terminated_then_killed() -> None:
    code = (
        "import signal, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    seen = Recorder()
    started = time.monotonic()

    result = run_command(
        _command(code), on_event=seen, cancel=lambda: bool(seen.texts("out")), grace_s=GRACE_S
    )

    assert result.outcome is JobOutcome.CANCELLED
    assert result.exit_code == -9
    assert time.monotonic() - started < 60


def test_a_child_that_ignores_only_sigint_ends_with_sigterm() -> None:
    code = (
        "import signal, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    seen = Recorder()

    result = run_command(
        _command(code), on_event=seen, cancel=lambda: bool(seen.texts("out")), grace_s=GRACE_S
    )

    assert result.outcome is JobOutcome.CANCELLED
    assert result.exit_code == -15


def test_cancel_stops_the_children_of_the_child_too() -> None:
    code = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    seen = Recorder()

    run_command(
        _command(code), on_event=seen, cancel=lambda: bool(seen.texts("out")), grace_s=GRACE_S
    )

    assert _wait_dead(int(seen.texts("out")[0]))


def test_a_child_left_behind_that_holds_the_output_does_not_hold_the_job() -> None:
    code = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(4)'],"
        " start_new_session=True)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    seen = Recorder()
    started = time.monotonic()

    result = run_command(
        _command(code),
        on_event=seen,
        cancel=lambda: bool(seen.texts("out")),
        grace_s=GRACE_S,
        drain_s=0.5,
    )

    assert result.outcome is JobOutcome.CANCELLED
    assert time.monotonic() - started < 30


def test_a_cancel_that_is_true_from_the_start_still_ends_the_child() -> None:
    result = run_command(
        _command("import time; time.sleep(60)"),
        on_event=Recorder(),
        cancel=lambda: True,
        grace_s=GRACE_S,
    )

    assert result.outcome is JobOutcome.CANCELLED


def test_a_child_that_ends_cleanly_with_no_cancel_request_is_finished() -> None:
    result = run_command(_command("pass"), on_event=Recorder(), cancel=lambda: False)

    assert result.outcome is JobOutcome.FINISHED


def test_a_cancel_request_that_comes_after_the_child_ended_leaves_the_job_finished() -> None:
    # The cancel turns true only when the exit event is there; the child ignores the stop
    # signals and ends by itself with code 0 a moment later: the exit code decides.
    code = (
        "import json, signal, time\n"
        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print(json.dumps({'v': 1, 'type': 'exit', 'code': 0}), flush=True)\n"
        "time.sleep(0.5)\n"
    )
    seen = Recorder()

    result = run_command(
        _command(code),
        on_event=seen,
        cancel=lambda: ExitEvent(code=0) in seen.events,
        grace_s=10.0,
    )

    assert (result.outcome, result.exit_code) == (JobOutcome.FINISHED, 0)


def test_a_child_that_dies_of_sigint_counts_as_cancelled_like_exit_130() -> None:
    code = (
        "import os, signal\n"
        "signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
        "os.kill(os.getpid(), signal.SIGINT)"
    )

    result = run_command(_command(code), on_event=Recorder())

    assert (result.outcome, result.exit_code) == (JobOutcome.CANCELLED, -2)


def test_a_child_that_cannot_start_is_failed_without_an_exit_code() -> None:
    result = run_command(["/nonexistent/anima-merger-child"], on_event=Recorder())

    assert result.outcome is JobOutcome.FAILED
    assert result.exit_code is None
    assert "could not be started" in result.error_lines[0]
    assert "Python" in result.error_lines[0] and "try again" in result.error_lines[0]


def test_an_error_in_the_callback_stops_the_child_and_propagates() -> None:
    pids: list[int] = []

    def explode(event: JobEvent) -> None:
        if isinstance(event, RawLineEvent):
            pids.append(int(event.text))
            raise RuntimeError("callback failed")

    code = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"

    with pytest.raises(RuntimeError, match="callback failed"):
        run_command(_command(code), on_event=explode, grace_s=GRACE_S)

    assert _wait_dead(pids[0])


def test_the_child_has_no_stdin() -> None:
    code = "import sys; print(repr(sys.stdin.read()))"
    seen = Recorder()

    run_command(_command(code), on_event=seen)

    assert seen.texts("out") == ["''"]


def test_without_process_groups_the_child_itself_is_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What happens on Windows: no sessions, so the process is terminated directly.
    from anima_merger.jobs import runner

    monkeypatch.setattr(runner, "_POSIX", False)
    seen = Recorder()

    result = run_command(
        _command(READY_THEN_WAIT),
        on_event=seen,
        cancel=lambda: bool(seen.texts("out")),
        grace_s=GRACE_S,
    )

    assert result.outcome is JobOutcome.CANCELLED


def test_the_real_cli_runs_end_to_end_as_a_job(tmp_path: Path) -> None:
    model = write_checkpoint(tmp_path / "tiny.safetensors", blocks=28)
    seen = Recorder()

    result = run_job(JobSpec("inspect", ("inspect", str(model))), on_event=seen)

    assert result.outcome is JobOutcome.FINISHED
    assert result.exit_code == 0
    assert seen.events[-1] == ExitEvent(code=0)
    assert any("tiny.safetensors" in text for text in seen.texts("out"))
    assert not [e for e in seen.events if isinstance(e, RawLineEvent)]


def test_the_real_cli_reports_a_usage_error_as_a_failed_job(tmp_path: Path) -> None:
    seen = Recorder()

    result = run_job(JobSpec("bad", ("inspect",)), on_event=seen)

    assert (result.outcome, result.exit_code) == (JobOutcome.FAILED, 2)
    assert seen.events[-1] == ExitEvent(code=2)
    assert any("usage" in line for line in result.error_lines)


def test_a_job_with_a_working_folder_runs_there(tmp_path: Path) -> None:
    model = write_checkpoint(tmp_path / "tiny.safetensors", blocks=28)
    seen = Recorder()

    # a relative path, as a command typed in a terminal in that folder has it
    result = run_job(
        JobSpec("inspect", ("inspect", "tiny.safetensors"), cwd=tmp_path), on_event=seen
    )

    assert result.outcome is JobOutcome.FINISHED
    assert any(model.name in text for text in seen.texts("out"))


def test_a_job_whose_working_folder_is_gone_fails_with_a_message(tmp_path: Path) -> None:
    result = run_job(
        JobSpec("inspect", ("inspect", "x.safetensors"), cwd=tmp_path / "gone"),
        on_event=Recorder(),
    )

    assert result.outcome is JobOutcome.FAILED
    assert result.exit_code is None
    assert any("could not be started" in line for line in result.error_lines)
