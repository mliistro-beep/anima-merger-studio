"""The life of the jobs one page submits: start, lines, end, and the buttons that follow them.

Every operation page (Merge, Bake, Convert...) does the same with its jobs: it submits a check or
a start, collects the lines the job prints, learns how it ended and keeps its buttons off while
one of its jobs runs. `JobTracker` does this for a page; the page decides what the lines and the
end mean. `context` is whatever the page wants back when the job ends (for the Merge page, the
absolute output path as it was when the job was submitted, not as the form says later).
`set_run_state` switches the buttons and says in their tooltips why they are off.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import cast

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QPushButton

from anima_merger.i18n import N_, t
from anima_merger.jobs.queue import JobSnapshot
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.job_worker import JobWorker

BUSY_TIP = N_("A check or a job of this page is still running. Wait until it ends.")


@dataclass(frozen=True)
class JobEnd:
    kind: str
    spec: JobSpec
    context: object
    lines: tuple[str, ...]
    job: JobSnapshot


@dataclass
class _Tracked:
    """A job of the page that has not ended yet (it collects its lines)."""

    kind: str
    spec: JobSpec
    context: object
    lines: list[str]


class JobTracker(QObject):
    """`lines_added(kind, lines)` while a job prints; `ended(JobEnd)` once when it ends;
    `busy_changed(bool)` when the page starts or stops having a job."""

    lines_added = Signal(str, object)
    ended = Signal(object)
    busy_changed = Signal(bool)

    def __init__(self, worker: JobWorker, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._worker = worker
        self._jobs: dict[int, _Tracked] = {}
        worker.lines_added.connect(self._on_lines)
        worker.outcome.connect(self._on_outcome)

    def is_busy(self) -> bool:
        return bool(self._jobs)

    def submit(self, kind: str, spec: JobSpec, context: object = None) -> int:
        """Queue `spec` and give its job id. `WorkerClosed` goes on to the page when the window
        is closing."""
        job = self._worker.submit(spec)
        self._jobs[job.job_id] = _Tracked(kind, spec, context, [])
        if len(self._jobs) == 1:
            self.busy_changed.emit(True)
        return job.job_id

    def _on_lines(self, job_id: int, lines: object) -> None:
        tracked = self._jobs.get(job_id)
        if tracked is None:
            return
        new = [str(line) for line in cast(Iterable[str], lines)]
        tracked.lines.extend(new)
        self.lines_added.emit(tracked.kind, new)

    def _on_outcome(self, job: JobSnapshot) -> None:
        tracked = self._jobs.pop(job.job_id, None)
        if tracked is None:
            return
        end = JobEnd(tracked.kind, tracked.spec, tracked.context, tuple(tracked.lines), job)
        if not self._jobs:
            self.busy_changed.emit(False)
        self.ended.emit(end)


@dataclass(frozen=True)
class RunButton:
    button: QPushButton
    ready_tip: str  # the tooltip while the button can be used


def set_run_state(buttons: Sequence[RunButton], *, busy: bool, blocker: str | None) -> None:
    """Enable the buttons when nothing blocks them. `blocker` is the reason a form cannot run
    yet (None: nothing blocks); a running job of the page comes first. The tooltip of a button
    that is off says why."""
    ready = not busy and blocker is None
    reason = t(BUSY_TIP) if busy else blocker
    for item in buttons:
        item.button.setEnabled(ready)
        item.button.setToolTip(item.ready_tip if ready else (reason or ""))
