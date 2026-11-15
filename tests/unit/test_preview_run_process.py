"""Running the generation script as a child process and reading its lines."""

import os
import signal
import sys
import threading
import time
from collections.abc import Generator
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from anima_merger.bootstrap.runner import MAX_LINE_CHARS
from anima_merger.preview.command import Launch
from anima_merger.preview.run_process import (
    ChildStartError,
    Event,
    Info,
    Kept,
    PartialCreated,
    Problem,
    ProfileTried,
    Saved,
    Step,
    Warn,
    parse_line,
    run_child,
    spawn_process,
)

SCRIPT = Path(__file__).with_name("fake_generate_script.py")


class FakeChild:
    """A child that says `output` and ends with `code`, or is interrupted after it."""

    def __init__(self, output: list[str], code: int = 0, interrupt: bool = False) -> None:
        self._output = output
        self._code = code
        self._interrupt = interrupt
        self.stopped_with: float | None = None

    def lines(self) -> Generator[str]:
        yield from self._output
        if self._interrupt:
            raise KeyboardInterrupt

    def wait(self) -> int:
        return self._code

    def stop(self, grace_s: float) -> None:
        self.stopped_with = grace_s


def launch_of(mode: str, output: Path) -> Launch:
    return Launch(
        Path(sys.executable),
        ("-I", str(SCRIPT), mode, str(output)),
        MappingProxyType({}),
        output.parent,
    )


@pytest.mark.parametrize(
    ("line", "event"),
    [
        ("STEP: 3/30", Step(3, 30)),
        ("PROFILE: block_swap", ProfileTried("block_swap")),
        ("INFO: 1 MiB free", Info("1 MiB free")),
        ("WARN: out of memory", Warn("out of memory")),
        ("ERROR: it failed", Problem("it failed")),
        ("IMAGE: /x/a.png", Saved("/x/a.png")),
        ("PARTIAL: created", PartialCreated()),
        ("PARTIAL: other", None),
        ("KEPT: /x/a.png.partial", Kept("/x/a.png.partial")),
        ("STEP: x/30", None),
        ("STEP: 3", None),
        ("STEP: 3/-1", None),
        ("STEP: ٣/30", None),
        ("NOTE: something", None),
        ("a plain line", None),
        ("", None),
    ],
)
def test_a_line_means_an_event_or_nothing(line: str, event: Event | None) -> None:
    assert parse_line(line) == event


def test_events_arrive_in_order_and_the_result_has_the_image() -> None:
    child = FakeChild(
        ["INFO: memory", "STEP: 1/2", "torch says hi", "STEP: 2/2", "IMAGE: /x/a.png"]
    )
    seen: list[Event] = []

    result = run_child(lambda launch: child, launch_of("ok", Path("/x/a.png")), seen.append)

    assert seen == [Info("memory"), Step(1, 2), Step(2, 2), Saved("/x/a.png")]
    assert (result.exit_code, result.image, result.problems) == (0, "/x/a.png", ())
    assert result.tail == ("torch says hi",)
    assert child.stopped_with is None


def test_problems_and_the_exit_code_are_kept() -> None:
    child = FakeChild(["ERROR: first", "ERROR: second"], code=3)

    result = run_child(lambda launch: child, launch_of("error", Path("/x/a.png")), lambda e: None)

    assert (result.exit_code, result.image) == (3, None)
    assert result.problems == ("first", "second")


def test_only_the_last_unknown_lines_are_kept() -> None:
    child = FakeChild([f"line {n}" for n in range(30)], code=1)

    result = run_child(lambda launch: child, launch_of("x", Path("/x/a.png")), lambda e: None)

    assert result.tail[-1] == "line 29"
    assert len(result.tail) == 8


def test_an_interrupt_stops_the_child_with_the_grace_time_and_goes_on() -> None:
    child = FakeChild(["STEP: 1/2"], interrupt=True)

    with pytest.raises(KeyboardInterrupt):
        run_child(
            lambda launch: child, launch_of("x", Path("/x/a.png")), lambda e: None, grace_s=2.5
        )

    assert child.stopped_with == 2.5


def test_an_error_of_the_event_handler_stops_the_child() -> None:
    child = FakeChild(["INFO: x"])

    def refuse(event: Event) -> None:
        raise BrokenPipeError

    with pytest.raises(BrokenPipeError):
        run_child(lambda launch: child, launch_of("x", Path("/x/a.png")), refuse)

    assert child.stopped_with is not None


def test_a_real_child_is_read_line_by_line_with_its_stderr(tmp_path: Path) -> None:
    out = tmp_path / "a.png"
    seen: list[Event] = []

    result = run_child(spawn_process, launch_of("ok", out), seen.append)

    assert result.exit_code == 0
    assert result.image == str(out)
    assert out.read_bytes() == b"png"
    assert seen[0] == Info("11000 MiB of GPU memory free, 12000 MiB of RAM available")
    assert Step(2, 2) in seen
    assert result.tail == ("a line of stderr",)


def test_a_real_child_that_reports_an_error_ends_with_its_code(tmp_path: Path) -> None:
    result = run_child(spawn_process, launch_of("error", tmp_path / "a.png"), lambda e: None)

    assert (result.exit_code, result.image) == (3, None)
    assert result.problems == ("Out of GPU memory even with the lightest profile.",)


def test_a_real_child_that_dies_without_the_final_line_is_seen_as_such(tmp_path: Path) -> None:
    result = run_child(spawn_process, launch_of("silent-death", tmp_path / "a.png"), lambda e: None)

    assert (result.exit_code, result.image, result.problems) == (7, None, ())
    assert result.tail == ("not a protocol line",)


def test_the_environment_of_the_launch_is_added_to_the_clean_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONHOME", "/nowhere")
    code = (
        "import os; print('INFO: ' + os.environ['CUDA_VISIBLE_DEVICES'] + ' '"
        " + str('PYTHONHOME' in os.environ))"
    )
    launch = Launch(
        Path(sys.executable),
        ("-I", "-c", code),
        MappingProxyType({"CUDA_VISIBLE_DEVICES": "1"}),
        tmp_path,
    )
    seen: list[Event] = []

    run_child(spawn_process, launch, seen.append)

    assert seen == [Info("1 False")]


def test_a_program_that_cannot_start_says_to_run_the_setup(tmp_path: Path) -> None:
    launch = Launch(tmp_path / "no-python", (), MappingProxyType({}), tmp_path)

    with pytest.raises(ChildStartError, match="anima-merger setup"):
        spawn_process(launch)


def test_a_carriage_return_ends_a_line_like_a_new_line(tmp_path: Path) -> None:
    code = "import sys; sys.stdout.write('INFO: a\\rINFO: b\\r\\nSTEP: 1/1\\n')"
    launch = Launch(Path(sys.executable), ("-I", "-c", code), MappingProxyType({}), tmp_path)
    seen: list[Event] = []

    run_child(spawn_process, launch, seen.append)

    assert seen == [Info("a"), Info("b"), Step(1, 1)]


def test_unusual_characters_of_the_output_are_made_visible(tmp_path: Path) -> None:
    code = "import sys; sys.stdout.buffer.write(b'INFO: \\x1b[31m red \\xff\\n')"
    launch = Launch(Path(sys.executable), ("-I", "-c", code), MappingProxyType({}), tmp_path)
    seen: list[Event] = []

    run_child(spawn_process, launch, seen.append)

    assert seen == [Info("<U+001B>[31m red �")]


def test_a_child_that_ignores_the_request_is_killed_after_the_grace_time(tmp_path: Path) -> None:
    out = tmp_path / "a.png"
    child = spawn_process(launch_of("stubborn", out))
    lines = child.lines()
    assert next(lines) == "INFO: 11000 MiB of GPU memory free, 12000 MiB of RAM available"
    assert next(lines) == "PROFILE: standard"
    assert next(lines) == "STEP: 1/2"

    started = time.monotonic()
    child.stop(0.3)

    assert time.monotonic() - started < 10
    assert child.wait() == -signal.SIGKILL
    lines.close()


def test_a_child_that_obeys_ends_at_once(tmp_path: Path) -> None:
    code = "import time; print('INFO: up', flush=True); time.sleep(60)"
    launch = Launch(Path(sys.executable), ("-I", "-c", code), MappingProxyType({}), tmp_path)
    child = spawn_process(launch)
    lines = child.lines()
    assert next(lines) == "INFO: up"

    child.stop(30.0)

    assert child.wait() == -signal.SIGTERM
    lines.close()


def test_the_terminal_interrupt_does_not_reach_the_child(tmp_path: Path) -> None:
    code = "import os; print('INFO: ' + str(os.getsid(0) == os.getpid()), flush=True)"
    launch = Launch(Path(sys.executable), ("-I", "-c", code), MappingProxyType({}), tmp_path)
    seen: list[Event] = []

    run_child(spawn_process, launch, seen.append)

    assert seen == [Info("True")]  # its own session: a Ctrl+C of the terminal is not sent to it


def process_lives(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until_gone(pid: int, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not process_lives(pid):
            return True
        time.sleep(0.05)
    return False


GRANDCHILD = (
    "import subprocess, sys, time\n"
    "g = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(60)'])\n"
    "print('INFO: ' + str(g.pid), flush=True)\n"
    "time.sleep(60)\n"
)


def test_stopping_the_child_stops_what_it_started_too(tmp_path: Path) -> None:
    launch = Launch(Path(sys.executable), ("-I", "-c", GRANDCHILD), MappingProxyType({}), tmp_path)
    child = spawn_process(launch)
    lines = child.lines()
    grandchild = int(next(lines).split(": ")[1])
    assert process_lives(grandchild)

    child.stop(5.0)

    assert wait_until_gone(grandchild)
    lines.close()


def test_a_second_interrupt_while_waiting_for_the_child_still_kills_it(tmp_path: Path) -> None:
    child = spawn_process(launch_of("stubborn", tmp_path / "a.png"))
    lines = child.lines()
    for _ in range(3):
        next(lines)
    process = child._process  # type: ignore[attr-defined]
    real_wait = process.wait
    interrupts = [KeyboardInterrupt()]

    def wait(*args: object, **kwargs: object) -> int:
        if interrupts:
            raise interrupts.pop()
        return real_wait(*args, **kwargs)  # type: ignore[no-any-return]

    process.wait = wait

    with pytest.raises(KeyboardInterrupt):
        child.stop(30.0)

    assert process.poll() == -signal.SIGKILL
    lines.close()


def test_stopping_closes_the_output_pipe_of_the_child(tmp_path: Path) -> None:
    child = spawn_process(launch_of("stubborn", tmp_path / "a.png"))
    process = child._process  # type: ignore[attr-defined]

    child.stop(0.2)

    assert process.stdout.closed


def test_a_very_long_line_without_a_newline_is_cut_and_the_next_line_still_comes(
    tmp_path: Path,
) -> None:
    code = "import sys\nsys.stdout.write('x' * 3_000_000)\nsys.stdout.write('\\nINFO: after\\n')\n"
    launch = Launch(Path(sys.executable), ("-I", "-c", code), MappingProxyType({}), tmp_path)
    child = spawn_process(launch)

    lines = list(child.lines())

    assert child.wait() == 0
    assert lines[-1] == "INFO: after"
    assert len(lines) == 2 and len(lines[0]) <= MAX_LINE_CHARS


@pytest.fixture
def previous_handlers() -> Generator[dict[int, Any]]:
    saved: dict[int, Any] = {
        number: signal.getsignal(number)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    }
    yield saved
    for number, handler in saved.items():
        signal.signal(number, handler)


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_a_signal_while_the_child_runs_is_an_interrupt_that_stops_it(
    number: int, previous_handlers: dict[int, Any]
) -> None:
    class Waiting(FakeChild):
        def lines(self) -> Generator[str]:
            os.kill(os.getpid(), number)
            time.sleep(2)  # the handler raises here
            yield "never"

    child = Waiting([])

    with pytest.raises(KeyboardInterrupt):
        run_child(lambda launch: child, launch_of("x", Path("/x/a.png")), lambda e: None)

    assert child.stopped_with is not None
    assert {n: signal.getsignal(n) for n in previous_handlers} == previous_handlers


def test_a_signal_right_after_the_start_still_stops_the_child(
    previous_handlers: dict[int, Any],
) -> None:
    child = FakeChild(["INFO: x"])

    def spawn(launch: Launch) -> FakeChild:
        os.kill(os.getpid(), signal.SIGTERM)  # arrives while the child is being started
        return child

    with pytest.raises(KeyboardInterrupt):
        run_child(spawn, launch_of("x", Path("/x/a.png")), lambda e: None)

    assert child.stopped_with is not None


def test_the_handlers_are_restored_when_the_child_cannot_be_started(
    previous_handlers: dict[int, Any],
) -> None:
    def spawn(launch: Launch) -> FakeChild:
        raise ChildStartError("no")

    with pytest.raises(ChildStartError):
        run_child(spawn, launch_of("x", Path("/x/a.png")), lambda e: None)

    assert {n: signal.getsignal(n) for n in previous_handlers} == previous_handlers


def test_outside_the_main_thread_the_handlers_are_left_alone() -> None:
    results: list[object] = []

    def work() -> None:
        results.append(
            run_child(lambda launch: FakeChild(["IMAGE: /x"]), launch_of("x", Path("/x")), print)
        )

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()

    assert len(results) == 1
