"""The `--events` mode: the command line reports on stdout as one JSON object per line.

It exists for the programs that run `anima-merger` as a subprocess (the app's job queue): they
must not scrape text meant for people. Every object has `"v": 1` and a `"type"`:

- `line`: `{"stream": "out" | "err", "text"}`, what the command would have printed;
- `progress`: `{"phase": str | null, "done", "total", "unit": "items" | "bytes"}`, at most about
  ten per second and always the last one of a phase, with no terminal needed;
- `finding`: `{"level": "warning" | "error", "code", "reliability": "certain" | "probable" |
  "to_verify", "message"}`, one finding of a check or of a finished job (the codes of
  `core.safety_types.Code`), once per code and message; the same text also comes as a `line`;
- `error`: `{"group", "message"}`, the error a command stopped with, by its group of
  `guide.error_groups` (errors with no card send none), once per group and message; the same text
  also comes as a `line`;
- `exit`: `{"code"}`, always the last line, whatever way the run ended.

The sink is set once by `main` (`run_with_events`); the central printers and progress helpers of
`cli` talk to it, so the commands do not know about it. Without `--events` there is no sink and
nothing here runs. Standard library only, no Qt.
"""

import contextlib
import json
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Literal, Protocol, TextIO

EVENT_VERSION = 1
EVENTS_FLAG = "--events"
MIN_PROGRESS_INTERVAL_S = 0.1  # about ten progress events per second
# What the child cuts before encoding, so that an event always fits the reader's line limit.
MAX_EVENT_TEXT_CHARS = 2000
MAX_PHASE_CHARS = 200
_ELLIPSIS = "..."

type Channel = Literal["out", "err"]
type Unit = Literal["items", "bytes"]
type _Progress = tuple[str | None, int, int, Unit]


class _Timer(Protocol):
    daemon: bool

    def start(self) -> None: ...

    def cancel(self) -> None: ...


type TimerFactory = Callable[[float, Callable[[], None]], _Timer]

_EXIT_UNEXPECTED = 1
_EXIT_INTERRUPTED = 130


def wants_events(argv: Sequence[str]) -> bool:
    """True when `--events` stands among the global options, before the command name."""
    for token in argv:
        if token == EVENTS_FLAG:
            return True
        if not token.startswith("-"):
            return False
    return False


def _cut(text: str, limit: int) -> str:
    """`text` as it is, or cut to `limit` characters with `...` at the end to say so."""
    if len(text) <= limit:
        return text
    return text[: limit - len(_ELLIPSIS)] + _ELLIPSIS


def _daemon_timer(interval: float, function: Callable[[], None]) -> _Timer:
    timer = threading.Timer(interval, function)
    timer.daemon = True
    return timer


class EventSink:
    """Writes events to `stream`, one JSON object per line, flushed at once.

    Text and phase names are cut to a safe length before they are encoded, so an event always
    fits the line limit of the reader. A progress event that arrives too soon after the previous
    one is held back; it is written when the next event, a new phase, the end of a progress
    (`done >= total`), `flush_progress`, `exit` or, if nothing follows, a short timer comes.
    The timer runs on another thread, so every method takes the lock of the sink.
    """

    def __init__(
        self,
        stream: TextIO,
        *,
        clock: Callable[[], float] = time.monotonic,
        min_interval_s: float = MIN_PROGRESS_INTERVAL_S,
        timer_factory: TimerFactory = _daemon_timer,
    ) -> None:
        self._stream = stream
        self._clock = clock
        self._min_interval_s = min_interval_s
        self._timer_factory = timer_factory
        self._lock = threading.RLock()
        self._last_progress_at: float | None = None
        self._last_phase: str | None = None
        self._held: _Progress | None = None
        self._timer: _Timer | None = None
        self._closed = False
        self._findings: set[tuple[str, str]] = set()
        self._errors: set[tuple[str, str]] = set()

    def text(self, channel: Channel, raw: str) -> None:
        """One `line` event per line of `raw`, the characters a print would have written."""
        if not raw:
            return
        with self._lock:
            self.flush_progress()
            lines = raw.split("\n")
            if lines[-1] == "":
                lines.pop()
            for line in lines:
                text = _cut(line, MAX_EVENT_TEXT_CHARS)
                self._write({"type": "line", "stream": channel, "text": text})

    def error(self, group: str, message: str) -> None:
        """One `error` event, the first time this group and message come."""
        text = _cut(message, MAX_EVENT_TEXT_CHARS)
        with self._lock:
            if (group, text) in self._errors:
                return
            self._errors.add((group, text))
            self.flush_progress()
            self._write({"type": "error", "group": group, "message": text})

    def finding(self, level: str, code: str, reliability: str, message: str) -> None:
        """One `finding` event, the first time this code and message come (a check and the job
        after it can report the same one)."""
        text = _cut(message, MAX_EVENT_TEXT_CHARS)
        with self._lock:
            if (code, text) in self._findings:
                return
            self._findings.add((code, text))
            self.flush_progress()
            self._write(
                {
                    "type": "finding",
                    "level": level,
                    "code": code,
                    "reliability": reliability,
                    "message": text,
                }
            )

    def progress(self, phase: str | None, done: int, total: int, unit: Unit = "items") -> None:
        with self._lock:
            held = self._held
            if held is not None and held[0] != phase:
                self.flush_progress()
            now = self._clock()
            last = self._last_progress_at
            due = last is None or phase != self._last_phase or now - last >= self._min_interval_s
            if done >= total or due:
                self._send_progress((phase, done, total, unit))
                return
            self._held = (phase, done, total, unit)
            if self._timer is None:
                elapsed = 0.0 if last is None else now - last
                self._start_timer(self._min_interval_s - elapsed)

    def flush_progress(self) -> None:
        with self._lock:
            self._cancel_timer()
            held, self._held = self._held, None
            if held is not None:
                self._send_progress(held)

    def exit(self, code: int) -> None:
        """The last event. A reader that went away is not an error here: nobody is left to tell."""
        with self._lock, contextlib.suppress(OSError, ValueError):
            try:
                self.flush_progress()
                self._write({"type": "exit", "code": code})
            finally:
                self._closed = True
                self._cancel_timer()

    def _start_timer(self, delay: float) -> None:
        timer = self._timer_factory(max(delay, 0.0), self._flush_from_timer)
        timer.daemon = True
        self._timer = timer
        timer.start()

    def _cancel_timer(self) -> None:
        timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()

    def _flush_from_timer(self) -> None:
        """Runs on the timer thread: a held progress nothing followed is written now."""
        with self._lock:
            self._timer = None
            if self._closed:
                return
            with contextlib.suppress(OSError, ValueError):  # a reader that went away
                self.flush_progress()

    def _send_progress(self, progress: _Progress) -> None:
        self._cancel_timer()
        self._held = None
        phase, done, total, unit = progress
        self._last_progress_at = self._clock()
        self._last_phase = phase
        shown = None if phase is None else _cut(phase, MAX_PHASE_CHARS)
        self._write(
            {"type": "progress", "phase": shown, "done": done, "total": total, "unit": unit}
        )

    def _write(self, fields: dict[str, object]) -> None:
        line = json.dumps({"v": EVENT_VERSION, **fields}, ensure_ascii=False, separators=(",", ":"))
        self._stream.write(line + "\n")
        self._stream.flush()


_active: EventSink | None = None


def active_sink() -> EventSink | None:
    """The sink of this run, or None when `--events` was not given."""
    return _active


def finding(level: str, code: str, reliability: str, message: str) -> None:
    """A `finding` event when `--events` was given; nothing otherwise."""
    if _active is not None:
        _active.finding(level, code, reliability, message)


def error(group: str, message: str) -> None:
    """An `error` event when `--events` was given; nothing otherwise."""
    if _active is not None:
        _active.error(group, message)


@contextlib.contextmanager
def use_sink(sink: EventSink) -> Iterator[None]:
    global _active
    previous = _active
    _active = sink
    try:
        yield
    finally:
        _active = previous


def run_with_events(run: Callable[[], int]) -> int:
    """Run `run` with a sink on stdout and end with an `exit` event, whatever happens."""
    _use_utf8(sys.stdout)
    sink = EventSink(sys.stdout)
    with use_sink(sink):
        try:
            code = run()
        except KeyboardInterrupt:
            sink.exit(_EXIT_INTERRUPTED)
            raise
        except BaseException:
            sink.exit(_EXIT_UNEXPECTED)
            raise
        sink.exit(code)
    return code


def _use_utf8(stream: TextIO) -> None:
    """Events are UTF-8 whatever the locale; what it cannot encode (lone surrogates) is escaped."""
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="backslashreplace")
