"""Runs one `anima-merger --events` command as a child process and reports its events.

The child gets an argument list (never a shell), no stdin and a cleaned environment, and on POSIX
its own process group, so cancelling reaches what it started. Its stdout and its stderr are both
read: stdout lines become events (`parse_stdout_line`), stderr lines raw `err` lines. A cancel
request (`cancel()`, polled several times a second) sends SIGINT to the group, like Ctrl+C, then
SIGTERM, then SIGKILL, waiting `grace_s` after each.

The result is decided once, after the child has exited: finished (exit 0), cancelled (exit 130
or a cancel request) or failed (any other code, with the last lines it wrote on stderr).
Callbacks run on the calling thread; an error in one stops the child and propagates.

Stdout is a protocol: its lines are read as they are (not cut at the length of a line of text,
which would break the JSON) up to a high limit, and made safe to show only after decoding (see
`events`); a line over the limit is a raw "line too long". Stderr is plain text and is cleaned
and cut as it is read. Events are for display: what comes after the first `exit` event on stdout
is ignored, and the result never depends on the `exit` event, only on the real exit code.
"""

import os
import signal
import subprocess  # nosec B404 - running the command line of the app is what this module is for
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import IO, cast

from anima_merger.bootstrap.runner import clean_environment
from anima_merger.core.child_output import (
    CANCELLED,
    DONE,
    DRAIN_S,
    HELD,
    OutputPump,
    clean_line,
    stop_process,
)
from anima_merger.core.jobs import CancelFn
from anima_merger.i18n import t
from anima_merger.jobs.events import (
    ExitEvent,
    JobEvent,
    LineEvent,
    RawLineEvent,
    parse_stdout_line,
    stderr_line,
)
from anima_merger.jobs.spec import JobSpec

JOB_GRACE_S = 8.0
EXIT_CANCELLED = 130  # the exit code of a command stopped with Ctrl+C
_CANCELLED_CODES = (EXIT_CANCELLED, -signal.SIGINT)  # also: killed by SIGINT itself
ERROR_LINES_KEPT = 10

_POSIX = os.name == "posix"
_STDOUT, _STDERR = 0, 1
_SOFT_SIGNALS = (signal.SIGINT, signal.SIGTERM)


class JobOutcome(StrEnum):
    FINISHED = "finished"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class JobResult:
    outcome: JobOutcome
    exit_code: int | None  # None: the command could not even start
    error_lines: tuple[str, ...]  # the last lines of error output; empty unless it failed


def _never() -> bool:
    return False


def run_job(
    spec: JobSpec,
    *,
    on_event: Callable[[JobEvent], None],
    cancel: CancelFn = _never,
    grace_s: float = JOB_GRACE_S,
    drain_s: float = DRAIN_S,
    environment: Mapping[str, str] | None = None,
) -> JobResult:
    """Run `spec` as `python -m anima_merger --events ...` and return how it ended."""
    return run_command(
        spec.command,
        cwd=spec.cwd,
        on_event=on_event,
        cancel=cancel,
        grace_s=grace_s,
        drain_s=drain_s,
        environment=environment,
    )


def _not_started_text(exc: OSError, cwd: Path | None) -> str:
    if cwd is not None and not os.path.isdir(cwd):
        return t(
            "The command could not be started: the folder it runs in ({folder}) is not there "
            "any more. Put it back, or run the command again from a terminal in another folder",
            folder=clean_line(str(cwd)),
        )
    return t(
        "The command could not be started ({error}: {details}). Check that the Python the "
        "app runs with is still installed where it was, then try again",
        error=type(exc).__name__,
        details=exc,
    )


def run_command(
    command: Sequence[str],
    *,
    on_event: Callable[[JobEvent], None],
    cancel: CancelFn = _never,
    grace_s: float = JOB_GRACE_S,
    drain_s: float = DRAIN_S,
    environment: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> JobResult:
    """Run `command` (an argument list) like `run_job`; the seam the tests use with a fake child.

    `grace_s`: how long the child gets to exit after each stop signal; `drain_s`: how long its
    output is still read after it exited (something it started may hold the pipes open)."""
    cleaned = clean_environment(os.environ if environment is None else environment)
    try:
        process = subprocess.Popen(  # nosec B603 - an argument list, no shell
            list(command),
            env=cleaned,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=_POSIX,
        )
    except OSError as exc:
        return JobResult(JobOutcome.FAILED, None, (_not_started_text(exc, cwd),))
    errors: deque[str] = deque(maxlen=ERROR_LINES_KEPT)
    asked = False
    exited = False  # an `exit` event was seen: nothing after it counts

    def asked_to_stop() -> bool:
        nonlocal asked
        asked = asked or cancel()
        return asked

    def on_line(stream: int, text: str) -> None:
        nonlocal exited
        if stream == _STDOUT and exited:
            return
        event = stderr_line(text) if stream == _STDERR else parse_stdout_line(text)
        exited = exited or isinstance(event, ExitEvent)
        if isinstance(event, LineEvent | RawLineEvent) and event.stream == "err":
            errors.append(event.text)
        on_event(event)

    pump = OutputPump(
        [cast(IO[bytes], process.stdout), cast(IO[bytes], process.stderr)],
        protocol_streams=(_STDOUT,),
        drain_s=drain_s,
    )
    pump.start()
    outcome = None  # stays None when a callback raises or an interrupt arrives
    stopped = False
    try:
        outcome = pump.follow(process, on_line, asked_to_stop)
        if outcome != DONE:  # what is left of the child and its children must not go on
            stopped = True
            stop_process(
                process,
                _SOFT_SIGNALS,
                grace_s if outcome == CANCELLED else 0.0,
                group=_POSIX,
                force_group=outcome == HELD,
                tick=lambda seconds: pump.pump(on_line, seconds),  # it may print while it stops
            )
            pump.drain(on_line)  # its last words: "Cancelled; nothing was written", the exit event
    finally:
        if not stopped and outcome != DONE:
            stop_process(process, _SOFT_SIGNALS, 0.0, group=_POSIX)
        pump.release()
    return _result(process.wait(), asked, errors)


def _result(exit_code: int, asked: bool, errors: "deque[str]") -> JobResult:
    if exit_code == 0:
        return JobResult(JobOutcome.FINISHED, 0, ())
    if asked or exit_code in _CANCELLED_CODES:
        return JobResult(JobOutcome.CANCELLED, exit_code, ())
    return JobResult(JobOutcome.FAILED, exit_code, tuple(errors))
