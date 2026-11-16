"""A model field: path, Browse (only `.safetensors`), and what the file is, read from its header.

The header is read in a daemon thread of its own through `core.inspect.inspect_file` (never
tensors), so a slow disk cannot freeze the window. A field follows one read at a time: the answer
for the latest path counts, an older one is dropped. The words come from
`viewmodel.model_summary`.
"""

import threading
import time

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.inspect import FileReport, inspect_file
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.viewmodel.model_summary import (
    Expect,
    ModelPathError,
    ModelSummary,
    check_model_path,
    summarize,
)

FILE_FILTER = "Safetensors models (*.safetensors)"
_ERROR_STYLE = "color: #b00020;"
_READING_TEXT = "Reading the file header..."
_READ_FAILED = (
    "The file could not be read ({problem}). Check that it is still there and that you may "
    "open it, then choose it again."
)

_POLL_MS = 25


_READERS: list[threading.Thread] = []  # read threads that may still run; touched by the GUI thread


def wait_for_reads(timeout_ms: int) -> bool:
    """Wait until no header read is running (for tests and for closing); False when one still
    runs after `timeout_ms` (a read stuck on a dead disk is never waited for forever)."""
    deadline = time.monotonic() + timeout_ms / 1000
    for thread in tuple(_READERS):
        thread.join(max(0.0, deadline - time.monotonic()))
    _READERS[:] = [thread for thread in _READERS if thread.is_alive()]
    return not _READERS


def _describe(failure: Exception) -> str:
    """What went wrong in words: the kind of exception and its text when it has one."""
    if isinstance(failure, AnimaMergerError):
        return str(failure)
    detail = (failure.strerror if isinstance(failure, OSError) else None) or str(failure)
    name = type(failure).__name__
    return f"{name}: {detail}" if detail else name


class _ReadJob:
    """One header read. Its thread fills `report` or `problem` and sets `finished`; the field
    looks at it from the window's thread with a timer, so the thread touches no Qt object and
    nothing depends on a field that is still alive when the read ends."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.finished = threading.Event()
        self.report: FileReport | None = None
        self.problem: str | None = None

    def run(self) -> None:
        try:
            self.report = inspect_file(self.path)
        except Exception as failure:  # noqa: BLE001 - whatever happens becomes a text, never a lost thread
            self.problem = _describe(failure)
        finally:
            self.finished.set()


def _start(job: _ReadJob) -> None:
    """Run a read in its own daemon thread: the interpreter does not wait for it at exit, and a
    read stuck on a hung disk costs one idle thread, not a place in a shared pool."""
    _READERS[:] = [thread for thread in _READERS if thread.is_alive()]
    thread = threading.Thread(target=job.run, name="anima-header-read", daemon=True)
    _READERS.append(thread)
    thread.start()


class ModelPicker(QWidget):
    block_count_changed = Signal(int)  # a usable file: its block count (a lower bound for a LoRA)
    cleared = Signal()  # no usable file any more
    summary_changed = Signal(object)  # the ModelSummary shown

    def __init__(self, label: str, expect: Expect = "any", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._expect: Expect = expect
        self._block_count: int | None = None
        self.picker = PathPicker(label, "file", "Choose a .safetensors file", FILE_FILTER)
        self.summary_label = plain_label(wrap=True)
        self._shown_text: str | None = None  # the text whose file was last looked at
        self.picker.path_changed.connect(self.set_path)
        self._job: _ReadJob | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.picker)
        layout.addWidget(self.summary_label)

    def path(self) -> str:
        return self.picker.path()

    def block_count(self) -> int | None:
        """The block count of the usable file shown, else None."""
        return self._block_count

    def is_reading(self) -> bool:
        """Whether a header read of this field is still running."""
        return self._job is not None

    def set_path(self, text: str) -> None:
        """Show `text` in the field and look at the file (once per text: leaving the field
        again without a change does not read the file again)."""
        if text == self._shown_text:
            return
        self._shown_text = text
        self._job = None  # a read of the previous path is not wanted any more
        self._timer.stop()
        if self.picker.path() != text:
            self.picker.set_path(text)
        if not text.strip():
            self._show(None, "")
            return
        try:
            path = check_model_path(text)
        except ModelPathError as problem:
            self._show(None, str(problem), error=True)
            return
        self.summary_label.setStyleSheet("")
        self.summary_label.setText(_READING_TEXT)
        self._job = _ReadJob(str(path))
        _start(self._job)
        self._timer.start()

    def _poll(self) -> None:
        job = self._job
        if job is None or not job.finished.is_set():
            return
        self._timer.stop()
        self._job = None
        if job.report is None:
            problem = job.problem or "the read ended without an answer"
            self._show(None, _READ_FAILED.format(problem=problem), error=True)
            return
        summary = summarize(job.report, self._expect)
        self._show(summary, summary.text, error=not summary.ok)

    def _show(self, summary: ModelSummary | None, text: str, *, error: bool = False) -> None:
        self.summary_label.setText(text)
        self.summary_label.setStyleSheet(_ERROR_STYLE if error else "")
        if error:
            self._shown_text = None  # the same path may be chosen again once the file is fixed
        previous = self._block_count
        usable = summary is not None and summary.ok and summary.block_count is not None
        self._block_count = summary.block_count if summary is not None and usable else None
        if summary is not None:
            self.summary_changed.emit(summary)
        if usable and self._block_count is not None:
            self.block_count_changed.emit(self._block_count)
        elif previous is not None or summary is None:
            self.cleared.emit()
