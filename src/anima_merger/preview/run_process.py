"""Run the generation script as a child process and read what it says, line by line.

The protocol is the one of `script_run.py` (one line each, `KIND: text`): `INFO`, `PROFILE`,
`STEP d/t`, `MERGE d/t`, `WARN`, `PARTIAL created`, `KEPT path`, `IMAGE path`, `ERROR` and, for a
grid, `CELL n/t` (the cell that is sampled), `PARTIAL created PATH` and `SHEET path` (a summary
sheet that was written); `blocks` adds `DIFF path` and `CSV path` (a difference image and the
table of scores were written) and `SCORE cell mean changed share` (`share` is `-` when it is not
known; the numbers are plain digits and within their range). `DIFF` and `CSV` are heeded only for
a final name, `diff_NN.png` and `blocks.csv`. A line of any other kind
(sd-scripts and torch print their own, and a traceback is one) is not an event: the last few are
kept, so that a child that died without a word can be reported with what it printed.
Both output streams of the child are read as one, in the order they arrive.

Standard library only, and no Qt. The child is started through a `Spawn` function, so the tests
replace it with a fake: `spawn_process` is the real one, an argument list and never a shell.
Whatever ends the run early (Ctrl+C, SIGTERM and SIGHUP included) stops the child and what it
started (its whole process group) before the error goes on: they are asked to end, and killed if
they take longer than the grace time.
"""

import contextlib
import math
import os
import re
import signal
import subprocess  # nosec B404 - the generation script is started from the venv of the app
import threading
from collections import deque
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from pathlib import PurePath
from typing import IO, Any, Protocol, cast

from anima_merger.bootstrap.runner import clean_environment
from anima_merger.core.child_output import LineSplitter
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.run_notes import note_written
from anima_merger.preview.command import Launch

# How long a child that was asked to stop may take to end before it is killed.
KILL_GRACE_S = 5.0
TAIL_LINES = 8
_READ_BYTES = 65536
_POSIX = os.name == "posix"


class ChildStartError(AnimaMergerError):
    """The generation script could not be started."""


@dataclass(frozen=True)
class Step:
    done: int
    total: int


@dataclass(frozen=True)
class MergeStep:
    """The tensors of the temporary merge made so far, while the DiT loads."""

    done: int
    total: int


@dataclass(frozen=True)
class ProfileTried:
    name: str


@dataclass(frozen=True)
class Info:
    text: str


@dataclass(frozen=True)
class Warn:
    text: str


@dataclass(frozen=True)
class Problem:
    text: str


@dataclass(frozen=True)
class Saved:
    path: str


@dataclass(frozen=True)
class CellStart:
    """A grid: the cell `number` of `total` is being sampled."""

    number: int
    total: int


@dataclass(frozen=True)
class SheetSaved:
    """A sheet of the grid was written (the summary image), at `path`."""

    path: str


@dataclass(frozen=True)
class DiffSaved:
    """`blocks`: a difference image was written, at `path`."""

    path: str


@dataclass(frozen=True)
class ScoresSaved:
    """`blocks`: the table of scores (`blocks.csv`) was written, at `path`."""

    path: str


@dataclass(frozen=True)
class ScoreLine:
    """`blocks`: the scores of the cell file `file` (see `preview/blocks_scores.py`); `share` is
    None when it is not known."""

    file: str
    mean_diff: float
    changed_pct: float
    share: float | None


@dataclass(frozen=True)
class PartialCreated:
    """The script created `<image>.partial` itself: this run owns the file. A grid says which
    file (`path`), as it makes many."""

    path: str | None = None


@dataclass(frozen=True)
class Kept:
    """The image is finished but could not take its name: it stays as `<image>.partial`, which
    must not be deleted."""

    path: str


Event = (
    Step
    | MergeStep
    | CellStart
    | ProfileTried
    | Info
    | Warn
    | Problem
    | Saved
    | SheetSaved
    | DiffSaved
    | ScoresSaved
    | ScoreLine
    | PartialCreated
    | Kept
)
OnEvent = Callable[[Event], None]


@dataclass(frozen=True)
class RunResult:
    """How the child ended: its exit code, the image it said it saved, the problems it
    reported and the last lines it printed that were not part of the protocol."""

    exit_code: int
    image: str | None
    problems: tuple[str, ...]
    tail: tuple[str, ...]


class Child(Protocol):
    def lines(self) -> Generator[str]:
        """The lines of its output, already safe to show, until it closes the output."""
        ...

    def wait(self) -> int:
        """Wait for it to end and return its exit code."""
        ...

    def stop(self, grace_s: float) -> None:
        """Ask it to end, kill it after `grace_s` seconds, and wait until it is gone."""
        ...


Spawn = Callable[[Launch], Child]


def _count(text: str) -> tuple[int, int] | None:
    """`done/total` as two whole numbers, or None."""
    done, _, total = text.partition("/")
    if not (done.isascii() and done.isdigit() and total.isascii() and total.isdigit()):
        return None
    return int(done), int(total)


def _step(text: str) -> Step | None:
    count = _count(text)
    return None if count is None else Step(*count)


def _cell(text: str) -> CellStart | None:
    count = _count(text)
    return None if count is None else CellStart(*count)


def _merge_step(text: str) -> MergeStep | None:
    count = _count(text)
    return None if count is None else MergeStep(*count)


_SCORE_FIELDS = 4
_NO_SHARE = "-"
_SCORE_CELL = re.compile(r"cell_[0-9]{2,3}\.png")
_SCORE_NUMBER = re.compile(r"[0-9]{1,6}(\.[0-9]{1,12})?")  # plain digits: no sign, `_`, exponent
_MAX_MEAN_DIFF = 255.0  # a difference of channel values 0 to 255
_MAX_CHANGED_PCT = 100.0
_MAX_SHARE = 10_000.0  # a mean difference of 255 over the least the LoRA off may differ by (0.05)
_DIFF_FILE = re.compile(r"diff_[0-9]{2,3}\.png")
_CSV_FILE = "blocks.csv"


def _score_number(text: str, maximum: float) -> float | None:
    """A number written in plain digits, from 0 to `maximum`, or None."""
    if not _SCORE_NUMBER.fullmatch(text):
        return None
    number = float(text)
    return number if math.isfinite(number) and number <= maximum else None


def _diff_saved(text: str) -> DiffSaved | None:
    return DiffSaved(text) if _DIFF_FILE.fullmatch(PurePath(text).name) else None


def _scores_saved(text: str) -> ScoresSaved | None:
    return ScoresSaved(text) if PurePath(text).name == _CSV_FILE else None


def _score(text: str) -> ScoreLine | None:
    parts = text.split(" ")
    if len(parts) != _SCORE_FIELDS or not _SCORE_CELL.fullmatch(parts[0]):
        return None
    mean_diff = _score_number(parts[1], _MAX_MEAN_DIFF)
    changed_pct = _score_number(parts[2], _MAX_CHANGED_PCT)
    share = None if parts[3] == _NO_SHARE else _score_number(parts[3], _MAX_SHARE)
    if mean_diff is None or changed_pct is None or (share is None and parts[3] != _NO_SHARE):
        return None
    return ScoreLine(parts[0], mean_diff, changed_pct, share)


# The events that name a file the script published: the History lists them (`core.run_notes`).
_WRITTEN_EVENTS = (Saved, SheetSaved, DiffSaved, ScoresSaved)

_TEXT_EVENTS: dict[str, Callable[[str], Event]] = {
    "PROFILE": ProfileTried,
    "INFO": Info,
    "WARN": Warn,
    "ERROR": Problem,
    "IMAGE": Saved,
    "SHEET": SheetSaved,
    "KEPT": Kept,
}
_PARTIAL_CREATED = "created"


def _partial(text: str) -> PartialCreated | None:
    if text == _PARTIAL_CREATED:
        return PartialCreated()
    named = text.removeprefix(_PARTIAL_CREATED + " ")
    return PartialCreated(named) if named != text and named else None


_READERS: dict[str, Callable[[str], Event | None]] = {
    "STEP": _step,
    "MERGE": _merge_step,
    "CELL": _cell,
    "SCORE": _score,
    "PARTIAL": _partial,
    "DIFF": _diff_saved,
    "CSV": _scores_saved,
}


def parse_line(line: str) -> Event | None:
    """The event a line of the script means, or None when it is not one of the protocol."""
    kind, separator, text = line.partition(": ")
    if not separator:
        return None
    read = _READERS.get(kind)
    if read is not None:
        return read(text)
    make = _TEXT_EVENTS.get(kind)
    return None if make is None else make(text)


_STOP_SIGNALS = tuple(
    getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, name)
)


class _SignalsAsInterrupt:
    """While active (POSIX, main thread only), SIGINT, SIGTERM and SIGHUP raise KeyboardInterrupt,
    so that a closed terminal or a `kill` ends the run through the path of Ctrl+C and the child
    is stopped. While `deferred`, a signal is only remembered and raised when that ends: a child
    that is being started is then known to the caller before the interrupt arrives."""

    def __init__(self) -> None:
        self._previous: dict[int, Any] = {}
        self._deferring = False
        self._pending = False

    def __enter__(self) -> "_SignalsAsInterrupt":
        if _POSIX and threading.current_thread() is threading.main_thread():
            for number in _STOP_SIGNALS:
                self._previous[number] = signal.signal(number, self._handle)
        return self

    def __exit__(self, *_exc: object) -> None:
        for number, handler in self._previous.items():
            signal.signal(number, handler)

    def _handle(self, _number: int, _frame: object) -> None:
        if self._deferring:
            self._pending = True
            return
        raise KeyboardInterrupt

    @contextlib.contextmanager
    def deferred(self) -> Iterator[None]:
        self._deferring = True
        try:
            yield
        finally:
            self._deferring = False
        if self._pending:
            self._pending = False
            raise KeyboardInterrupt


def run_child(
    spawn: Spawn, launch: Launch, on_event: OnEvent, *, grace_s: float = KILL_GRACE_S
) -> RunResult:
    """Start the script, give every event to `on_event` as it arrives and return how it ended.

    Raises what `spawn` raises. On any error or interrupt (a SIGTERM or SIGHUP of the app counts
    as one) the child is stopped first, the whole process group of it, and the error goes on.
    """
    child: Child | None = None
    problems: list[str] = []
    image: str | None = None
    tail: deque[str] = deque(maxlen=TAIL_LINES)
    with _SignalsAsInterrupt() as interrupts:
        try:
            with interrupts.deferred():
                child = spawn(launch)
            for line in child.lines():
                event = parse_line(line)
                if event is None:
                    tail.append(line)
                    continue
                if isinstance(event, Problem):
                    problems.append(event.text)
                elif isinstance(event, Saved):
                    image = event.path
                if isinstance(event, _WRITTEN_EVENTS):
                    note_written(event.path)
                on_event(event)
            exit_code = child.wait()
        except BaseException:
            if child is not None:
                child.stop(grace_s)
            raise
    return RunResult(exit_code, image, tuple(problems), tuple(tail))


class PopenChild:
    """A real child process, with its two output streams read as one."""

    def __init__(self, process: "subprocess.Popen[bytes]") -> None:
        self._process = process

    def lines(self) -> Generator[str]:
        splitter = LineSplitter()
        descriptor = cast(IO[bytes], self._process.stdout).fileno()
        try:
            while chunk := os.read(descriptor, _READ_BYTES):
                yield from splitter.feed(chunk)
            yield from splitter.finish()
        finally:
            cast(IO[bytes], self._process.stdout).close()

    def wait(self) -> int:
        return self._process.wait()

    def _signal(self, *, force: bool) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):  # already gone
            if _POSIX:
                os.killpg(self._process.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif force:
                self._process.kill()
            else:
                self._process.terminate()

    def stop(self, grace_s: float) -> None:
        """The whole process group is asked to end and killed after the grace time. A second
        interrupt during the wait does not skip the kill: it goes on after the child is gone."""
        interrupt: BaseException | None = None
        try:
            self._signal(force=False)
            self._process.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            pass
        except BaseException as exc:  # noqa: BLE001 - re-raised below, after the kill
            interrupt = exc
        # always, also when the child itself ended: a process it started may have ignored the
        # request and still hold the GPU
        self._signal(force=True)
        while True:
            try:
                self._process.wait()
                break
            except BaseException as exc:  # noqa: BLE001 - a repeated interrupt: wait again
                interrupt = interrupt or exc
        if self._process.stdout is not None:
            self._process.stdout.close()
        if interrupt is not None:
            raise interrupt


def spawn_process(launch: Launch) -> Child:
    """Start `launch`: its program with its arguments, never a shell, no input, the output
    streams joined. It runs in its own session, so the Ctrl+C of the terminal reaches only
    the app, which then stops the script in order."""
    environment = {**clean_environment(os.environ), **launch.env}
    try:
        process = subprocess.Popen(  # nosec B603 - an argument list built by generation_launch
            [str(launch.program), *launch.arguments],
            cwd=launch.working_dir,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=_POSIX,
            shell=False,
        )
    except OSError as exc:
        raise ChildStartError(
            f"The generation could not be started ({type(exc).__name__}: {exc.strerror}). "
            "Run 'anima-merger setup' to check the runtime"
        ) from exc
    return PopenChild(process)
