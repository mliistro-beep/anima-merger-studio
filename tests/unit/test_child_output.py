"""Reading the output of a child and stopping it (shared by the install and job runners)."""

import os
import signal
import subprocess
import sys
import time

import pytest

from anima_merger.core import child_output
from anima_merger.core.child_output import (
    LINE_TOO_LONG,
    PROTOCOL_MAX_LINE_CHARS,
    LineSplitter,
    clean_line,
    stop_process,
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_dead(pid: int, seconds: float = 10.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


def test_a_protocol_splitter_keeps_a_long_line_whole_and_does_not_clean_it() -> None:
    splitter = LineSplitter(protocol=True)
    line = "\x1b" + "a" * 5000

    assert splitter.feed((line + "\n").encode()) == [line]


def test_a_protocol_splitter_replaces_a_line_over_its_limit_and_drops_the_rest_of_it() -> None:
    splitter = LineSplitter(protocol=True)
    chunk = b"x" * 40000

    lines = [
        *splitter.feed(chunk),
        *splitter.feed(chunk),  # now 80000 characters of one line: over the limit
        *splitter.feed(chunk + b"\nnext\n"),
    ]

    assert lines == [LINE_TOO_LONG, "next"]
    assert PROTOCOL_MAX_LINE_CHARS < 80000


def test_a_protocol_splitter_replaces_a_complete_line_over_its_limit() -> None:
    splitter = LineSplitter(protocol=True)
    data = b"y" * (PROTOCOL_MAX_LINE_CHARS + 1) + b"\nok\n"

    assert splitter.feed(data) == [LINE_TOO_LONG, "ok"]


def test_the_default_splitter_still_cleans_and_cuts() -> None:
    assert LineSplitter().feed(b"a\x1bb\n") == [clean_line("a\x1bb")]


def test_a_protocol_splitter_gives_the_unfinished_last_line() -> None:
    splitter = LineSplitter(protocol=True)

    assert splitter.feed(b"abc") == []
    assert splitter.finish() == ["abc"]


def test_the_last_signal_goes_to_the_group_of_a_child_that_was_not_waited_for_yet() -> None:
    grandchild_code = (
        "import os, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print(os.getpid(), flush=True)\n"
        "time.sleep(60)\n"
    )
    child = (
        "import subprocess, sys\n"
        f"subprocess.Popen([sys.executable, '-c', {grandchild_code!r}])\n"  # prints its pid
    )
    process = subprocess.Popen(  # noqa: S603 - fixed argument list
        [sys.executable, "-c", child], stdout=subprocess.PIPE, start_new_session=True
    )
    assert process.stdout is not None
    grandchild = int(process.stdout.readline())  # the child itself is gone by now or soon

    stop_process(process, (signal.SIGTERM,), 5.0, group=True)

    assert _wait_dead(grandchild)  # it ignored SIGTERM: the final kill of the group got it
    assert process.returncode is not None
    process.stdout.close()


def test_a_child_that_was_waited_for_does_not_get_the_final_signal_to_its_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Its process group number may belong to someone else now: no signal by that number.
    process = subprocess.Popen(  # noqa: S603 - fixed argument list
        [sys.executable, "-c", "pass"], start_new_session=True
    )
    process.wait()
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "killpg", lambda pid, number: sent.append((pid, number)))

    stop_process(process, (), 0.0, group=True)

    assert sent == []


def test_force_group_signals_the_group_even_when_the_child_was_waited_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What a held output means: the child exited but something it started keeps the pipe.
    process = subprocess.Popen(  # noqa: S603 - fixed argument list
        [sys.executable, "-c", "pass"], start_new_session=True
    )
    process.wait()
    sent: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "killpg", lambda pid, number: sent.append((pid, number)))

    stop_process(process, (), 0.0, group=True, force_group=True)

    assert sent == [(process.pid, signal.SIGKILL)]


def test_stop_process_without_groups_kills_only_the_child(monkeypatch: pytest.MonkeyPatch) -> None:
    process = subprocess.Popen(  # noqa: S603 - fixed argument list
        [sys.executable, "-c", "import time; time.sleep(60)"]
    )

    stop_process(process, (signal.SIGTERM,), 5.0, group=False)

    assert process.returncode is not None


def test_the_tick_runs_while_stop_process_waits_for_the_child() -> None:
    code = (
        "import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "print('ready', flush=True)\ntime.sleep(60)"
    )
    process = subprocess.Popen(  # noqa: S603 - fixed argument list
        [sys.executable, "-c", code], stdout=subprocess.PIPE, start_new_session=True
    )
    assert process.stdout is not None
    process.stdout.readline()
    ticks: list[float] = []

    def tick(seconds: float) -> None:
        ticks.append(seconds)
        time.sleep(seconds)

    stop_process(process, (signal.SIGINT,), 0.3, group=True, tick=tick)

    assert process.returncode == -signal.SIGKILL
    assert ticks
    assert all(0 < seconds <= 0.3 for seconds in ticks)
    process.stdout.close()


def test_without_groups_a_child_that_ignores_the_soft_signal_is_killed() -> None:
    code = (
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    process = subprocess.Popen(  # noqa: S603 - fixed argument list
        [sys.executable, "-c", code], stdout=subprocess.PIPE
    )
    assert process.stdout is not None
    process.stdout.readline()

    stop_process(process, (signal.SIGTERM,), 0.2, group=False)

    assert process.returncode == -signal.SIGKILL
    process.stdout.close()


def test_a_child_reaped_by_someone_else_counts_as_exited(monkeypatch: pytest.MonkeyPatch) -> None:
    process = subprocess.Popen(  # noqa: S603 - fixed argument list
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )

    def reaped(*_args: object) -> None:
        raise ChildProcessError

    monkeypatch.setattr(os, "waitid", reaped)
    try:
        assert child_output._has_exited(process, group=True) is True
    finally:
        process.kill()
        process.wait()


def test_pump_with_no_open_stream_just_waits_its_time() -> None:
    pump = child_output.OutputPump([])
    started = time.monotonic()

    pump.pump(lambda _stream, _line: None, 0.05)

    assert time.monotonic() - started >= 0.04
