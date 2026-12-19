"""The step runner of the installer, driven with small real processes of our own interpreter."""

import os
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.bootstrap import runner
from anima_merger.bootstrap.plan import InstallPlan, InstallStep
from anima_merger.bootstrap.runner import (
    MAX_LINE_CHARS,
    OutputLine,
    PlanNotReady,
    StepFailed,
    StepStarted,
    clean_environment,
    clean_line,
    run_plan,
)
from anima_merger.core.jobs import Cancelled

PYTHON = sys.executable


def python_step(tmp_path: Path, key: str, code: str, *, marker: bool = True) -> InstallStep:
    return InstallStep(
        key,
        f"Step {key}",
        (PYTHON, "-c", code),
        tmp_path,
        tmp_path / "markers" / f"{key}.stamp" if marker else None,
        f"stamp of {key}",
    )


def plan_of(*steps: InstallStep) -> InstallPlan:
    return InstallPlan(steps, ())


class Recorder:
    def __init__(self) -> None:
        self.events: list[object] = []

    def __call__(self, event: object) -> None:
        self.events.append(event)

    @property
    def lines(self) -> list[str]:
        return [e.text for e in self.events if isinstance(e, OutputLine)]

    @property
    def started(self) -> list[tuple[int, int, str]]:
        return [
            (e.position, e.total, e.step.key) for e in self.events if isinstance(e, StepStarted)
        ]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A killed process nobody has collected yet still has a pid: it is dead all the same.
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
    except OSError:
        return False
    return state != "Z"


def wait_dead(pid: int, seconds: float = 5.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return False


def test_the_steps_run_in_order_and_leave_their_markers(tmp_path: Path) -> None:
    first = python_step(tmp_path, "one", "open('one.txt', 'w').write('1'); print('first')")
    second = python_step(tmp_path, "two", "print(open('one.txt').read() + ' then second')")
    seen = Recorder()

    run_plan(plan_of(first, second), report=seen)

    assert seen.started == [(1, 2, "one"), (2, 2, "two")]
    assert seen.lines == ["first", "1 then second"]
    assert (tmp_path / "markers" / "one.stamp").read_text() == "stamp of one\n"
    assert (tmp_path / "markers" / "two.stamp").read_text() == "stamp of two\n"


def test_a_step_without_a_marker_writes_none(tmp_path: Path) -> None:
    run_plan(plan_of(python_step(tmp_path, "one", "pass", marker=False)), report=Recorder())
    assert not (tmp_path / "markers").exists()


def test_an_empty_plan_does_nothing() -> None:
    seen = Recorder()
    run_plan(plan_of(), report=seen)
    assert seen.events == []


def test_a_failed_step_stops_the_run_and_leaves_no_marker(tmp_path: Path) -> None:
    bad = python_step(tmp_path, "bad", "print('before'); raise SystemExit(3)")
    after = python_step(tmp_path, "after", "open('after.txt', 'w')")
    seen = Recorder()

    with pytest.raises(StepFailed) as caught:
        run_plan(plan_of(bad, after), report=seen)

    assert caught.value.step == bad
    assert caught.value.exit_code == 3
    text = str(caught.value)
    assert "Step bad" in text
    assert "exit code 3" in text
    assert "again" in text
    assert seen.lines == ["before"]
    assert not (tmp_path / "markers").exists()
    assert not (tmp_path / "after.txt").exists()


def test_the_error_output_is_reported_with_the_rest(tmp_path: Path) -> None:
    code = "import sys; print('out'); sys.stdout.flush(); print('err', file=sys.stderr)"
    seen = Recorder()
    run_plan(plan_of(python_step(tmp_path, "one", code)), report=seen)
    assert sorted(seen.lines) == ["err", "out"]


def test_progress_redraws_and_a_last_line_without_a_newline_are_lines(tmp_path: Path) -> None:
    code = "import sys; sys.stdout.write('10%\\r50%\\r100%\\r\\nlast'); sys.stdout.flush()"
    seen = Recorder()
    run_plan(plan_of(python_step(tmp_path, "one", code)), report=seen)
    assert seen.lines == ["10%", "50%", "100%", "last"]


def test_output_that_is_not_text_is_made_safe(tmp_path: Path) -> None:
    code = "import sys; sys.stdout.buffer.write(b'red \\x1b[31m bad \\xff end\\n')"
    seen = Recorder()
    run_plan(plan_of(python_step(tmp_path, "one", code)), report=seen)
    assert seen.lines == ["red <U+001B>[31m bad � end"]


def test_clean_line_escapes_control_characters_and_bounds_the_length() -> None:
    assert clean_line("plain àè 日本") == "plain àè 日本"
    assert clean_line("a\tb") == "a\tb"
    assert clean_line("a\x00b‮b") == "a<U+0000>b<U+202E>b"
    long = clean_line("x" * (MAX_LINE_CHARS + 50))
    assert len(long) == MAX_LINE_CHARS
    assert long.endswith("...")


def test_a_plan_with_problems_is_refused_before_anything_runs(tmp_path: Path) -> None:
    step = python_step(tmp_path, "one", "open('one.txt', 'w')")
    seen = Recorder()

    with pytest.raises(PlanNotReady) as caught:
        run_plan(InstallPlan((step,), ("git not found.", "No usable Python.")), report=seen)

    assert "git not found." in str(caught.value)
    assert "No usable Python." in str(caught.value)
    assert seen.events == []
    assert not (tmp_path / "one.txt").exists()


def test_a_command_that_cannot_start_is_a_failed_step(tmp_path: Path) -> None:
    step = InstallStep("ghost", "Step ghost", (str(tmp_path / "no-such-program"),), tmp_path)
    with pytest.raises(StepFailed) as caught:
        run_plan(plan_of(step), report=Recorder())
    assert caught.value.exit_code is None
    assert "could not be started" in str(caught.value)
    assert "FileNotFoundError" in str(caught.value)


def test_a_missing_working_folder_is_a_failed_step(tmp_path: Path) -> None:
    step = InstallStep("one", "Step one", (PYTHON, "-c", "pass"), tmp_path / "missing")
    with pytest.raises(StepFailed, match="could not be started"):
        run_plan(plan_of(step), report=Recorder())


def test_the_steps_get_no_input(tmp_path: Path) -> None:
    code = "import sys; print(repr(sys.stdin.read()))"
    seen = Recorder()
    run_plan(plan_of(python_step(tmp_path, "one", code)), report=seen)
    assert seen.lines == ["''"]


def test_the_environment_of_the_steps_is_cleaned(tmp_path: Path) -> None:
    names = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PIP_INDEX_URL", "KEPT_FOR_TEST")
    code = f"import os; print([n for n in {names!r} if n in os.environ])"
    environment = {**os.environ, **dict.fromkeys(names, "/somewhere")}
    seen = Recorder()

    run_plan(plan_of(python_step(tmp_path, "one", code)), report=seen, environment=environment)

    assert seen.lines == ["['KEPT_FOR_TEST']"]


def test_clean_environment_keeps_the_pip_cache_of_the_data_folder() -> None:
    cleaned = clean_environment({"PIP_CACHE_DIR": "/app/data/cache/pip", "PIP_INDEX_URL": "x"})

    assert cleaned["PIP_CACHE_DIR"] == "/app/data/cache/pip"
    assert "PIP_INDEX_URL" not in cleaned


def test_clean_environment_drops_what_would_change_python_and_pip() -> None:
    cleaned = clean_environment(
        {
            "PATH": "/usr/bin",
            "HOME": "/home/x",
            "PYTHONPATH": "/a",
            "PYTHONSTARTUP": "/b",
            "PIP_CONFIG_FILE": "/c",
            "pip_index_url": "http://x",
            "VIRTUAL_ENV": "/d",
            "CONDA_PREFIX": "/e",
            # Set by git when the setup is started from a hook: it would redirect our git.
            "GIT_DIR": "/repo/.git",
            "GIT_SSH_COMMAND": "evil",
            "HTTPS_PROXY": "http://proxy",
        }
    )
    assert cleaned == {
        "PATH": "/usr/bin",
        "HOME": "/home/x",
        "HTTPS_PROXY": "http://proxy",
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
        "PYTHONNOUSERSITE": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_NO_INPUT": "1",
        "PIP_CONFIG_FILE": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
    }


def test_cancel_before_the_first_step_runs_nothing(tmp_path: Path) -> None:
    seen = Recorder()
    with pytest.raises(Cancelled):
        run_plan(
            plan_of(python_step(tmp_path, "one", "open('one.txt', 'w')")),
            report=seen,
            cancel=lambda: True,
        )
    assert seen.events == []
    assert not (tmp_path / "one.txt").exists()


def test_cancel_between_two_steps_does_not_start_the_second(tmp_path: Path) -> None:
    first = python_step(tmp_path, "one", "pass")
    second = python_step(tmp_path, "two", "open('two.txt', 'w')")
    marker = tmp_path / "markers" / "one.stamp"

    with pytest.raises(Cancelled):
        run_plan(plan_of(first, second), report=Recorder(), cancel=marker.exists)

    assert marker.exists()  # the first step was complete
    assert not (tmp_path / "two.txt").exists()


def test_a_child_left_behind_cannot_hold_the_run(tmp_path: Path) -> None:
    # The step exits at once; its child keeps the output open for a minute.
    code = (
        "import subprocess, sys; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(child.pid)"
    )
    seen = Recorder()
    started = time.monotonic()

    run_plan(plan_of(python_step(tmp_path, "leaky", code)), report=seen)

    assert time.monotonic() - started < 15
    assert wait_dead(int(seen.lines[0]))
    assert (tmp_path / "markers" / "leaky.stamp").exists()


def test_a_child_that_escaped_the_stop_does_not_hold_the_run_either(tmp_path: Path) -> None:
    # A child in a session of its own is out of reach of the stop and keeps the output open.
    code = (
        "import subprocess, sys; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "start_new_session=True); print(child.pid)"
    )
    seen = Recorder()
    started = time.monotonic()

    try:
        run_plan(plan_of(python_step(tmp_path, "daemon", code)), report=seen)
        assert time.monotonic() - started < 15
        assert (tmp_path / "markers" / "daemon.stamp").exists()
    finally:
        os.kill(int(seen.lines[0]), signal.SIGKILL)


def test_a_step_that_closes_its_output_and_goes_on_can_be_cancelled(tmp_path: Path) -> None:
    code = "import os, time; os.close(1); os.close(2); time.sleep(60)"
    started = time.monotonic()

    with pytest.raises(Cancelled):
        run_plan(
            plan_of(python_step(tmp_path, "mute", code)),
            report=Recorder(),
            cancel=lambda: time.monotonic() - started > 0.5,
        )

    assert time.monotonic() - started < 20


def test_an_error_while_reporting_does_not_leave_the_step_running(tmp_path: Path) -> None:
    pids: list[int] = []

    def broken(event: object) -> None:
        if isinstance(event, OutputLine):
            pids.append(int(event.text))
            raise RuntimeError("the window is gone")

    with pytest.raises(RuntimeError, match="the window is gone"):
        run_plan(plan_of(python_step(tmp_path, "slow", SPAWN_AND_SLEEP)), report=broken)

    assert wait_dead(pids[0])


def test_a_huge_line_without_an_end_is_reported_cut_and_bounded(tmp_path: Path) -> None:
    code = (
        "import sys; "
        "[sys.stdout.write('A' * 65536) for _ in range(160)]; "
        "sys.stdout.write('\\nafter\\n')"
    )
    seen = Recorder()

    run_plan(plan_of(python_step(tmp_path, "flood", code)), report=seen)

    assert len(seen.lines) == 2
    assert len(seen.lines[0]) == MAX_LINE_CHARS
    assert seen.lines[0].endswith("...")
    assert seen.lines[1] == "after"


def test_a_character_split_between_two_reads_is_put_back_together(tmp_path: Path) -> None:
    code = (
        "import sys, time; out = sys.stdout.buffer; "
        "out.write(b'caff\\xc3'); out.flush(); time.sleep(0.3); "
        "out.write(b'\\xa8\\r'); out.flush(); time.sleep(0.3); out.write(b'\\nnext\\n')"
    )
    seen = Recorder()
    run_plan(plan_of(python_step(tmp_path, "split", code)), report=seen)
    assert seen.lines == ["caffè", "next"]


SPAWN_AND_SLEEP = (
    "import subprocess, sys, time; "
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
    "print(child.pid); sys.stdout.flush(); time.sleep(60)"
)


def test_cancel_stops_the_step_and_its_children(tmp_path: Path) -> None:
    seen = Recorder()
    started = time.monotonic()

    with pytest.raises(Cancelled):
        run_plan(
            plan_of(python_step(tmp_path, "slow", SPAWN_AND_SLEEP)),
            report=seen,
            cancel=lambda: bool(seen.lines),
        )

    assert time.monotonic() - started < 20
    assert wait_dead(int(seen.lines[0]))
    assert not (tmp_path / "markers").exists()


def test_cancel_also_stops_a_step_that_prints_nothing(tmp_path: Path) -> None:
    started = time.monotonic()

    with pytest.raises(Cancelled):
        run_plan(
            plan_of(python_step(tmp_path, "silent", "import time; time.sleep(60)")),
            report=Recorder(),
            cancel=lambda: time.monotonic() - started > 0.3,
        )

    assert time.monotonic() - started < 20


def test_a_step_that_ignores_the_request_is_killed_after_the_grace(tmp_path: Path) -> None:
    code = (
        "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ready'); sys.stdout.flush(); time.sleep(60)"
    )
    seen = Recorder()
    started = time.monotonic()

    with pytest.raises(Cancelled):
        run_plan(
            plan_of(python_step(tmp_path, "deaf", code)),
            report=seen,
            cancel=lambda: bool(seen.lines),
            grace_s=0.3,
        )

    assert time.monotonic() - started < 20


def test_an_interrupt_while_reporting_does_not_leave_the_step_running(tmp_path: Path) -> None:
    pids: list[int] = []

    def interrupt(event: object) -> None:
        if isinstance(event, OutputLine):
            pids.append(int(event.text))
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_plan(plan_of(python_step(tmp_path, "slow", SPAWN_AND_SLEEP)), report=interrupt)

    assert wait_dead(pids[0])


def test_without_process_groups_the_step_itself_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # What happens on Windows: no sessions, so the process is terminated directly.
    monkeypatch.setattr(runner, "_POSIX", False)
    code = "import sys, time; print('ready'); sys.stdout.flush(); time.sleep(60)"
    seen = Recorder()

    with pytest.raises(Cancelled):
        run_plan(
            plan_of(python_step(tmp_path, "slow", code)),
            report=seen,
            cancel=lambda: bool(seen.lines),
        )

    assert seen.lines == ["ready"]


def test_a_marker_that_cannot_be_written_is_a_failed_step(tmp_path: Path) -> None:
    (tmp_path / "markers").write_text("a file where the folder should be")
    with pytest.raises(StepFailed, match="marker"):
        run_plan(plan_of(python_step(tmp_path, "one", "pass")), report=Recorder())


def test_the_folder_of_a_step_is_removed_before_its_command(tmp_path: Path) -> None:
    build = tmp_path / "build"
    (build / "lib").mkdir(parents=True)
    (build / "lib" / "old_module.py").write_text("stale")
    code = f"import os; print('left' if os.path.exists({str(build)!r}) else 'gone')"
    step = replace(python_step(tmp_path, "app", code), remove_first=build)
    recorder = Recorder()

    run_plan(plan_of(step), report=recorder)

    assert recorder.lines == ["gone"]


def test_a_missing_folder_to_remove_first_is_fine(tmp_path: Path) -> None:
    step = replace(python_step(tmp_path, "app", "print('ran')"), remove_first=tmp_path / "build")
    recorder = Recorder()
    run_plan(plan_of(step), report=recorder)
    assert recorder.lines == ["ran"]


def test_a_link_to_remove_first_loses_only_itself(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "keep.txt").write_text("mine")
    link = tmp_path / "build"
    link.symlink_to(target, target_is_directory=True)
    step = replace(python_step(tmp_path, "app", "print('ran')"), remove_first=link)

    run_plan(plan_of(step), report=Recorder())

    assert not os.path.lexists(link)
    assert (target / "keep.txt").read_text() == "mine"


def test_a_folder_that_cannot_be_removed_fails_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = tmp_path / "build"
    build.mkdir()

    def refuse(path: Path) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(runner, "remove_path", refuse)
    step = replace(python_step(tmp_path, "app", "print('ran')"), remove_first=build)
    recorder = Recorder()

    with pytest.raises(StepFailed) as failed:
        run_plan(plan_of(step), report=recorder)

    assert str(build) in str(failed.value)
    assert "Permission denied" in str(failed.value)
    assert recorder.lines == []
    assert not (tmp_path / "markers" / "app.stamp").exists()
