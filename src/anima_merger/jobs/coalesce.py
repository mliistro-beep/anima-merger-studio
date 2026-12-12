"""Coalescing of the events of running jobs before they reach a window.

The thread that runs a job calls `add` for every event; the window takes what piled up at its
own pace (`take`, from a timer). A child that prints thousands of lines a second therefore costs
the window one update per tick: progress is not kept here (the last value is in the queue), the
lines are kept in order but bounded, and what does not fit is dropped, oldest first, with a line
that says how many. No Qt here: a TUI can use it too.
"""

import threading
from collections import deque
from dataclasses import dataclass

from anima_merger.i18n import tn
from anima_merger.jobs.events import JobEvent, LineEvent, RawLineEvent

DEFAULT_MAX_PENDING_LINES = 2000  # per job, between two takes


@dataclass(frozen=True)
class EventBatch:
    lines: tuple[tuple[int, tuple[str, ...]], ...]  # (job id, lines), jobs in first-seen order

    @property
    def empty(self) -> bool:
        return not self.lines


class EventCoalescer:
    def __init__(self, max_pending_lines: int = DEFAULT_MAX_PENDING_LINES) -> None:
        if max_pending_lines < 1:
            raise ValueError("A coalescer must keep at least 1 line")
        self._max = max_pending_lines
        self._lock = threading.Lock()
        self._lines: dict[int, deque[str]] = {}
        self._dropped: dict[int, int] = {}

    def add(self, job_id: int, event: JobEvent) -> None:
        """Take note of an event (any thread); only text lines are kept, the rest shows nothing."""
        if isinstance(event, LineEvent | RawLineEvent):
            with self._lock:
                self._add_line(job_id, event.text)

    def take(self) -> EventBatch:
        """What piled up since the last call, which starts again from nothing."""
        with self._lock:
            lines = tuple(
                (job_id, self._with_note(job_id, pending))
                for job_id, pending in self._lines.items()
            )
            self._lines, self._dropped = {}, {}
        return EventBatch(lines)

    def _add_line(self, job_id: int, text: str) -> None:
        pending = self._lines.setdefault(job_id, deque())
        if len(pending) >= self._max:
            pending.popleft()
            self._dropped[job_id] = self._dropped.get(job_id, 0) + 1
        pending.append(text)

    def _with_note(self, job_id: int, pending: "deque[str]") -> tuple[str, ...]:
        dropped = self._dropped.get(job_id, 0)
        if not dropped:
            return tuple(pending)
        note = tn(
            "[{count} line was not shown here: the command wrote too many too fast]",
            "[{count} lines were not shown here: the command wrote too many too fast]",
            dropped,
        )
        return (note, *pending)
