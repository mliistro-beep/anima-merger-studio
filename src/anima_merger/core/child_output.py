"""Reading the output of a child process and stopping it, shared by the install runner
(`bootstrap/runner`) and the job runner (`jobs/runner`).

Standard library only, no Qt. A child's pipes are read by one thread each (a blocking read cannot
be interrupted), into one bounded queue: when the output comes faster than it is consumed, the
child waits. `OutputPump.follow` turns the chunks into safe lines, polls the cancel request and
tells how the output ended. `stop_process` asks the child and its process group to exit and kills
what does not.

Two kinds of output: text for people (`clean_line`: safe to show, cut at `MAX_LINE_CHARS`) and a
protocol (JSON lines the parent decodes itself): the second is read as it is, with a much higher
limit per line, and a line over it is replaced by `LINE_TOO_LONG`.
"""

import codecs
import contextlib
import os
import queue
import re
import signal
import subprocess  # nosec B404 - the child processes are started by the callers of this module
import threading
import time
import unicodedata
from collections.abc import Callable, Collection, Sequence
from typing import IO

from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.core.jobs import CancelFn

MAX_LINE_CHARS = 2000
# A protocol line is not cut at the length of a line of text: cutting JSON would break it.
PROTOCOL_MAX_LINE_CHARS = 65536
LINE_TOO_LONG = "<line too long, not shown>"
# How long a stopped child may take to exit before the next, harder, signal.
KILL_GRACE_S = 10.0

DONE, HELD, CANCELLED = "done", "held", "cancelled"

_MAX_PENDING_CHARS = 4 * MAX_LINE_CHARS
_POLL_S = 0.1
_READ_BYTES = 65536
_ELLIPSIS = "..."
_LINE_BREAK = re.compile(r"\r\n|\r|\n")
# After a child exited, how long its output is still read: a child it left behind can hold the
# pipe open for ever.
DRAIN_S = 1.0
_JOIN_S = 1.0
_QUEUE_CHUNKS = 64  # back-pressure: a child that prints faster than we read waits

type LineFn = Callable[[int, str], None]  # (index of the stream, a safe line)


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


class LineSplitter:
    """Turns chunks of output into lines, holding at most a bounded piece of text: a line longer
    than the bound is reported cut, and the rest of it is dropped.

    By default the lines are made safe to show (`clean_line`). With `protocol=True` they are
    kept exactly as written, up to `PROTOCOL_MAX_LINE_CHARS`; a longer line is reported as
    `LINE_TOO_LONG`, since a cut line would no longer be valid.
    """

    def __init__(self, *, protocol: bool = False) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._protocol = protocol
        self._max_pending = PROTOCOL_MAX_LINE_CHARS if protocol else _MAX_PENDING_CHARS
        self._pending = ""
        self._dropping = False

    def _shown(self, line: str) -> str:
        if not self._protocol:
            return clean_line(line)
        return line if len(line) <= PROTOCOL_MAX_LINE_CHARS else LINE_TOO_LONG

    def feed(self, chunk: bytes) -> list[str]:
        complete, self._pending = _split_lines(self._pending, self._decoder.decode(chunk))
        lines = []
        for line in complete:
            if self._dropping:  # the end of a line that was already reported cut
                self._dropping = False
                continue
            lines.append(self._shown(line))
        if len(self._pending) > self._max_pending:
            if not self._dropping:
                lines.append(self._shown(self._pending))
            self._pending = ""
            self._dropping = True
        return lines

    def finish(self) -> list[str]:
        rest = (self._pending + self._decoder.decode(b"", final=True)).rstrip("\r")
        return [self._shown(rest)] if rest and not self._dropping else []


def _split_lines(pending: str, data: str) -> tuple[tuple[str, ...], str]:
    """Split on \\n, \\r\\n and \\r (progress redraws); a trailing \\r waits for a possible \\n."""
    text = pending + data
    held = "\r" if text.endswith("\r") else ""
    parts = _LINE_BREAK.split(text[: len(text) - len(held)])
    return tuple(parts[:-1]), parts[-1] + held


class OutputPump:
    """Reads one or more pipes of a child, each in its own thread, and follows them.

    Create it with the pipes (`process.stdout`, ...), call `start`, then `follow` once, and always
    `release` afterwards. The index of a pipe in `streams` is what `follow` passes to `on_line`.
    """

    def __init__(
        self,
        streams: Sequence[IO[bytes]],
        *,
        protocol_streams: Collection[int] = (),
        drain_s: float = DRAIN_S,
    ) -> None:
        """`protocol_streams`: the indexes of the pipes that carry a protocol (see
        `LineSplitter`); `drain_s`: how long output is still read after the child exited."""
        self._streams = tuple(streams)
        self._drain_s = drain_s
        self._chunks: queue.Queue[tuple[int, bytes | None]] = queue.Queue(maxsize=_QUEUE_CHUNKS)
        self._readers = [
            threading.Thread(target=self._read, args=(index, stream), daemon=True)
            for index, stream in enumerate(self._streams)
        ]
        self._splitters = [
            LineSplitter(protocol=index in protocol_streams) for index in range(len(self._streams))
        ]
        self._open_streams = len(self._streams)

    def start(self) -> None:
        for reader in self._readers:
            reader.start()

    def _read(self, index: int, stream: IO[bytes]) -> None:
        """Thread body: every chunk of `stream`, then None at its end."""
        with contextlib.suppress(OSError, ValueError):
            while chunk := os.read(stream.fileno(), _READ_BYTES):
                self._chunks.put((index, chunk))
        self._chunks.put((index, None))

    def follow(self, process: "subprocess.Popen[bytes]", on_line: LineFn, cancel: CancelFn) -> str:
        """Report the output until the child is over. `DONE`: the output ended and the child
        exited; `HELD`: the child exited but something it started keeps the output open;
        `CANCELLED`."""
        exited_at: float | None = None
        outcome = DONE
        while self._open_streams:
            try:
                index, chunk = self._chunks.get(timeout=_POLL_S)
            except queue.Empty:
                if cancel():
                    return CANCELLED
                if process.poll() is None:
                    continue
                exited_at = time.monotonic() if exited_at is None else exited_at
                if time.monotonic() - exited_at < self._drain_s:
                    continue
                outcome = HELD
                break
            if chunk is None:
                self._open_streams -= 1
                continue
            self._report(index, chunk, on_line)
            if cancel():
                return CANCELLED
        self._finish_lines(on_line)
        while outcome == DONE and process.poll() is None:  # it closed its output and goes on
            if cancel():
                return CANCELLED
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=_POLL_S)
        return outcome

    def drain(self, on_line: LineFn) -> None:
        """After the child was stopped: report what it still wrote (its last words), for at most
        a moment, then the unfinished line of each pipe."""
        deadline = time.monotonic() + self._drain_s
        while self._open_streams and time.monotonic() < deadline:
            try:
                index, chunk = self._chunks.get(timeout=_POLL_S)
            except queue.Empty:
                continue
            if chunk is None:
                self._open_streams -= 1
            else:
                self._report(index, chunk, on_line)
        self._finish_lines(on_line)

    def pump(self, on_line: LineFn, seconds: float) -> None:
        """Report what the child writes for at most `seconds` (less if one chunk comes): the
        child is being stopped and must not stay blocked on a full pipe."""
        if not self._open_streams:
            time.sleep(seconds)
            return
        try:
            index, chunk = self._chunks.get(timeout=seconds)
        except queue.Empty:
            return
        if chunk is None:
            self._open_streams -= 1
        else:
            self._report(index, chunk, on_line)

    def _report(self, index: int, chunk: bytes, on_line: LineFn) -> None:
        for line in self._splitters[index].feed(chunk):
            on_line(index, line)

    def _finish_lines(self, on_line: LineFn) -> None:
        for index, splitter in enumerate(self._splitters):
            for line in splitter.finish():
                on_line(index, line)

    def release(self) -> None:
        """Let the reader threads end (one may be waiting for room in the queue) and close the
        pipes.

        A pipe is closed only once its thread is gone: closing it under a thread that still
        reads would let the thread read from whatever file gets the same number next. A thread
        that does not end within the wait (a child that escaped the stop still holds the pipe)
        keeps it.
        """
        deadline = time.monotonic() + _JOIN_S
        while any(r.is_alive() for r in self._readers) and time.monotonic() < deadline:
            with contextlib.suppress(queue.Empty):
                self._chunks.get(timeout=_POLL_S)
        for reader, stream in zip(self._readers, self._streams, strict=True):
            if not reader.is_alive():
                stream.close()


type TickFn = Callable[[float], None]  # called with the seconds it may take at most


def stop_process(
    process: "subprocess.Popen[bytes]",
    soft_signals: Sequence[int],
    grace_s: float,
    *,
    group: bool,
    force_group: bool = False,
    tick: TickFn | None = None,
) -> None:
    """Ask the child and its children to exit with each of `soft_signals` in turn (waiting
    `grace_s` after each), then kill what is left. `group`: the child leads its own process group
    (POSIX, `start_new_session`), so the signals go to all of it.

    While it waits, `tick(seconds)` (if given) is called in turn: the caller reads the output
    there, so a child that prints a lot while it stops is not blocked on a full pipe.

    The child is not reaped while it is waited for (the zombie keeps its process number), so the
    final kill of the group cannot reach another group that got the number. A child that was
    already waited for before (by `poll`) gets it only with `force_group`: its output was held
    open by something it started, which is still in the group.
    """
    try:
        for number in soft_signals:
            signal_process(process, number, group=group)
            _wait_exit(process, grace_s, tick, group=group)
            if _has_exited(process, group=group):
                break
    finally:
        # Also when the child itself exited or a second interrupt cut the wait short: a
        # grandchild may have ignored the request.
        if force_group or process.returncode is None:
            signal_process(process, None, group=group)
        process.wait()


def _has_exited(process: "subprocess.Popen[bytes]", *, group: bool) -> bool:
    """True when the child exited, without reaping it (POSIX groups) so that it stays a zombie."""
    if process.returncode is not None:
        return True
    if not group or not hasattr(os, "waitid"):
        return process.poll() is not None
    try:
        done = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:  # reaped by someone else
        return True
    return done is not None


def _wait_exit(
    process: "subprocess.Popen[bytes]", seconds: float, tick: TickFn | None, *, group: bool
) -> None:
    deadline = time.monotonic() + seconds
    while not _has_exited(process, group=group):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        step = min(remaining, _POLL_S)
        if tick is not None:
            tick(step)
        else:
            time.sleep(step)


def signal_process(process: "subprocess.Popen[bytes]", number: int | None, *, group: bool) -> None:
    """Send signal `number` (None: kill) to the child, or to its whole group when `group`.
    Without groups (Windows) only the child is reached and every soft signal is `terminate`."""
    with contextlib.suppress(ProcessLookupError, PermissionError):  # already gone
        if group:
            os.killpg(process.pid, signal.SIGKILL if number is None else number)
        elif number is None:
            process.kill()
        else:
            process.terminate()
