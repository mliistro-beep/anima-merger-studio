"""Runs the steps of an InstallPlan one after the other and reports their output.

Standard library only, and no Qt: the launcher, the `setup` command and (from M4, in a thread)
the setup window all use it.

Each command is an argument list, never a shell, with no input and a cleaned environment
(`clean_environment`), so the result does not depend on the terminal the install was started
from. On POSIX it runs in its own session: pip and venv start children and do not forward
signals, so stopping a step signals the whole group. A step's marker is written only after the
step succeeded, so a failed or cancelled install resumes from that step with a new plan.

The run ends in exactly one way: it returns (every step done), or raises `StepFailed`,
`PlanNotReady` or `core.jobs.Cancelled`. On every way out, an interrupt (Ctrl+C) included, the
step in progress is stopped before the function returns.
"""

import codecs
import contextlib
import os
import queue
import re
import signal
import subprocess  # nosec B404 - running the install steps is what this module is for
import threading
import time
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import IO, cast

from anima_merger.bootstrap.plan import InstallPlan, InstallStep
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.core.jobs import CancelFn, Cancelled
from anima_merger.core.safe_write import SafeWriteError, write_text_file

# How long a stopped step may take to exit before it is killed.
KILL_GRACE_S = 10.0
MAX_LINE_CHARS = 2000
_MAX_PENDING_CHARS = 4 * MAX_LINE_CHARS

_POSIX = os.name == "posix"
_POLL_S = 0.1
_READ_BYTES = 65536
_ELLIPSIS = "..."
_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_MARKER_SUFFIX = ".stamp"
# Variables that would make Python or pip behave differently from a fresh terminal.
# Variables that would make Python, pip or git behave differently from a fresh terminal. GIT_*
# matters when the setup is started from a git hook: GIT_DIR would point git at another repository.
_DROPPED_PREFIXES = ("PYTHON", "PIP_", "CONDA_", "VIRTUAL_ENV", "GIT_")
_FORCED = {
    "PYTHONUNBUFFERED": "1",
    "PYTHONUTF8": "1",
    "PYTHONNOUSERSITE": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "PIP_NO_INPUT": "1",
    # No pip.conf: an extra index configured there would change where packages come from.
    "PIP_CONFIG_FILE": os.devnull,
    "GIT_TERMINAL_PROMPT": "0",
}
# After a step exited, how long its output is still read: a child it left behind can hold the
# pipe open for ever.
_DRAIN_S = 1.0
_JOIN_S = 1.0
_QUEUE_CHUNKS = 64  # back-pressure: a step that prints faster than we read waits
_DONE, _HELD, _CANCELLED = "done", "held", "cancelled"


class InstallError(AnimaMergerError):
    """The installation could not be completed; the message says why and what to do."""


class PlanNotReady(InstallError):
    """The plan has problems (a missing tool): nothing was run."""


class StepFailed(InstallError):
    """A step did not succeed; `exit_code` is None when its command could not even start."""

    def __init__(self, step: InstallStep, exit_code: int | None, reason: str) -> None:
        super().__init__(
            f"The step '{step.title}' {reason}. Fix what the output above says, then run the "
            "setup again: it resumes from this step"
        )
        self.step = step
        self.exit_code = exit_code


@dataclass(frozen=True)
class StepStarted:
    position: int  # from 1
    total: int
    step: InstallStep


@dataclass(frozen=True)
class OutputLine:
    text: str  # already made safe to show and to log (see `clean_line`)


Event = StepStarted | OutputLine
ReportFn = Callable[[Event], None]


def clean_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """`environment` without what would change Python, pip or git, plus what a run without a
    terminal needs (unbuffered UTF-8 output, no prompts, no pip.conf). Proxy settings, PATH
    and HOME are kept."""
    kept = {
        name: value
        for name, value in environment.items()
        if not name.upper().startswith(_DROPPED_PREFIXES)
    }
    return {**kept, **_FORCED}


def clean_line(text: str) -> str:
    """A line of output made safe: control and invisible characters (the tab apart) are shown
    as `<U+XXXX>`, and the length is bounded."""
    shown = "".join(
        f"<U+{ord(char):04X}>"
        if char != "\t" and unicodedata.category(char) in FORBIDDEN_CATEGORIES
        else char
        for char in text[:MAX_LINE_CHARS]
    )
    if len(text) <= MAX_LINE_CHARS and len(shown) <= MAX_LINE_CHARS:
        return shown
    return shown[: MAX_LINE_CHARS - len(_ELLIPSIS)] + _ELLIPSIS


def _never() -> bool:
    return False


def run_plan(
    plan: InstallPlan,
    *,
    report: ReportFn,
    cancel: CancelFn = _never,
    environment: Mapping[str, str] | None = None,
    grace_s: float = KILL_GRACE_S,
) -> None:
    """Run every step of `plan`, reporting each start and each line of output to `report`.

    `cancel()` is asked before each step and several times a second while one runs.
    """
    check_ready(plan)
    cleaned = clean_environment(os.environ if environment is None else environment)
    for index, step in enumerate(plan.steps):
        if cancel():
            raise Cancelled("the installation was cancelled")
        report(StepStarted(index + 1, len(plan.steps), step))
        _run_step(step, report, cancel, cleaned, grace_s)
        _write_marker(step)


def check_ready(plan: InstallPlan) -> None:
    """Raise PlanNotReady when `plan` has problems: its commands then hold placeholders."""
    if plan.problems:
        raise PlanNotReady("The installation cannot start. " + " ".join(plan.problems))


def _write_marker(step: InstallStep) -> None:
    if step.marker is None:
        return
    try:
        step.marker.parent.mkdir(parents=True, exist_ok=True)
        write_text_file(step.stamp + "\n", step.marker, suffix=_MARKER_SUFFIX, overwrite=True)
    except (OSError, SafeWriteError) as exc:
        reason = f"succeeded, but its marker could not be written ({type(exc).__name__})"
        raise StepFailed(step, 0, reason) from exc


def _run_step(
    step: InstallStep,
    report: ReportFn,
    cancel: CancelFn,
    environment: Mapping[str, str],
    grace_s: float,
) -> None:
    try:
        process = subprocess.Popen(  # nosec B603 - an argument list from the planner, no shell
            list(step.command),
            cwd=step.working_dir,
            env=dict(environment),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=_POSIX,
        )
    except OSError as exc:
        raise StepFailed(step, None, f"could not be started ({type(exc).__name__})") from exc
    stream = cast(IO[bytes], process.stdout)  # opened with stdout=PIPE
    chunks: queue.Queue[bytes | None] = queue.Queue(maxsize=_QUEUE_CHUNKS)
    reader = threading.Thread(target=_read_into, args=(stream, chunks), daemon=True)
    reader.start()
    outcome = None  # stays None when `report` raises or an interrupt arrives
    try:
        outcome = _follow(process, chunks, report, cancel)
        if outcome == _CANCELLED:
            raise Cancelled("the installation was cancelled")
    finally:
        if outcome != _DONE:  # whatever is left of the step and its children must not go on
            _stop(process, grace_s if outcome == _CANCELLED else 0.0)
        _release(reader, chunks, stream)
    exit_code = process.wait()
    if exit_code != 0:
        raise StepFailed(step, exit_code, f"failed (exit code {exit_code})")


def _follow(
    process: "subprocess.Popen[bytes]",
    chunks: "queue.Queue[bytes | None]",
    report: ReportFn,
    cancel: CancelFn,
) -> str:
    """Report the output until the step is over. `_DONE`: the output ended and the step exited;
    `_HELD`: the step exited but something it started keeps the output open; `_CANCELLED`."""
    lines = LineSplitter()
    exited_at: float | None = None
    outcome = _DONE
    while True:
        try:
            chunk = chunks.get(timeout=_POLL_S)
        except queue.Empty:
            if cancel():
                return _CANCELLED
            if process.poll() is None:
                continue
            exited_at = time.monotonic() if exited_at is None else exited_at
            if time.monotonic() - exited_at < _DRAIN_S:
                continue
            outcome = _HELD
            break
        if chunk is None:
            break
        for line in lines.feed(chunk):
            report(OutputLine(line))
        if cancel():
            return _CANCELLED
    for line in lines.finish():
        report(OutputLine(line))
    while outcome == _DONE and process.poll() is None:  # it closed its output and goes on
        if cancel():
            return _CANCELLED
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=_POLL_S)
    return outcome


class LineSplitter:
    """Turns chunks of output into safe lines, holding at most a bounded piece of text: a line
    longer than the bound is reported cut, and the rest of it is dropped."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending = ""
        self._dropping = False

    def feed(self, chunk: bytes) -> list[str]:
        complete, self._pending = _split_lines(self._pending, self._decoder.decode(chunk))
        lines = []
        for line in complete:
            if self._dropping:  # the end of a line that was already reported cut
                self._dropping = False
                continue
            lines.append(clean_line(line))
        if len(self._pending) > _MAX_PENDING_CHARS:
            if not self._dropping:
                lines.append(clean_line(self._pending))
            self._pending = ""
            self._dropping = True
        return lines

    def finish(self) -> list[str]:
        rest = (self._pending + self._decoder.decode(b"", final=True)).rstrip("\r")
        return [clean_line(rest)] if rest and not self._dropping else []


def _read_into(stream: IO[bytes], chunks: "queue.Queue[bytes | None]") -> None:
    """Thread body: every chunk of `stream`, then None at its end."""
    with contextlib.suppress(OSError, ValueError):
        while chunk := os.read(stream.fileno(), _READ_BYTES):
            chunks.put(chunk)
    chunks.put(None)


def _release(
    reader: threading.Thread, chunks: "queue.Queue[bytes | None]", stream: IO[bytes]
) -> None:
    """Let the reader thread end (it may be waiting for room in the queue) and close the pipe.

    The pipe is closed only once the thread is gone: closing it under a thread that still reads
    would let the thread read from whatever file gets the same number next. A thread that does
    not end within the wait (a child that escaped the stop still holds the pipe) keeps it.
    """
    deadline = time.monotonic() + _JOIN_S
    while reader.is_alive() and time.monotonic() < deadline:
        with contextlib.suppress(queue.Empty):
            chunks.get(timeout=_POLL_S)
    if not reader.is_alive():
        stream.close()


def _split_lines(pending: str, data: str) -> tuple[tuple[str, ...], str]:
    """Split on \\n, \\r\\n and \\r (progress redraws); a trailing \\r waits for a possible \\n."""
    text = pending + data
    held = "\r" if text.endswith("\r") else ""
    parts = _LINE_BREAK.split(text[: len(text) - len(held)])
    return tuple(parts[:-1]), parts[-1] + held


def _stop(process: "subprocess.Popen[bytes]", grace_s: float) -> None:
    """Ask the step and its children to exit, and kill them if they take longer than the grace."""
    try:
        _signal(process, force=False)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=grace_s)
    finally:
        # Always, also when the step itself exited or a second interrupt cut the wait short:
        # a child may have ignored the request.
        _signal(process, force=True)
        process.wait()


def _signal(process: "subprocess.Popen[bytes]", *, force: bool) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):  # already gone
        if _POSIX:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        elif force:
            process.kill()
        else:
            process.terminate()
