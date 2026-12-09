"""Helpers of the Merge page tests: tiny checkpoints, a fake child that records the jobs."""

import threading
from collections.abc import Callable
from pathlib import Path

from anima_merger.jobs.events import ErrorEvent, FindingEvent, JobEvent, LineEvent
from anima_merger.jobs.runner import JobOutcome, JobResult
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.merge_page import MergePage
from anima_merger.ui.widgets.model_picker import ModelPicker
from tests.synthetic import write_checkpoint

from .helpers import wait_until


class FakeMerge:
    """A `run` for the worker: records each job and answers with the lines and the result the
    test gave for its kind (`check` or `merge`). `gate` holds a job until the test sets it."""

    def __init__(self) -> None:
        self.calls: list[JobSpec] = []
        self.check_lines: list[str] = [
            "Check passed: 0 errors and 0 warnings. Nothing was created."
        ]
        self.merge_lines: list[str] = []
        self.findings: list[FindingEvent] = []  # sent before the lines, by checks and merges
        self.errors: list[ErrorEvent] = []  # sent after the lines
        self.exit_code = 0
        self.produce: Path | None = None  # a model the merge "writes" at --out (else a stub)
        self.gate = threading.Event()
        self.gate.set()

    def __call__(
        self, spec: JobSpec, *, on_event: Callable[[JobEvent], None], cancel: Callable[[], bool]
    ) -> JobResult:
        self.calls.append(spec)
        self.gate.wait(10)
        checking = "--check" in spec.args
        for finding in self.findings:
            on_event(finding)
        for text in self.check_lines if checking else self.merge_lines:
            on_event(LineEvent(stream="out", text=text))
        for failure in self.errors:
            on_event(failure)
        if self.exit_code == 0:
            if not checking:
                self._write(spec)
            return JobResult(JobOutcome.FINISHED, 0, ())
        return JobResult(JobOutcome.FAILED, self.exit_code, ("boom",))

    def _write(self, spec: JobSpec) -> None:
        target = Path(next(a for a in spec.args if a.startswith("--out=")).removeprefix("--out="))
        if self.produce is not None:
            target.write_bytes(self.produce.read_bytes())
        else:
            target.write_bytes(b"made by the fake merge")


def page_of(window: MainWindow) -> MergePage:
    window.show_page("merge")
    page = window.stack.currentWidget()
    assert isinstance(page, MergePage)
    return page


def tiny(folder: Path, name: str, blocks: int = 28, seed: int = 1) -> Path:
    return write_checkpoint(folder / name, blocks=blocks, seed=seed, values="random")


def settle(page: MergePage) -> None:
    """Wait until every model field has read its file and the form check has answered."""
    wait_until(lambda: not any(p.is_reading() for p in page.fields.pickers))
    wait_until(lambda: not page.is_checking_form())


def fill(page: MergePage, a: Path, b: Path, out: Path, *, preset: str = "flat") -> None:
    """Choose two models, a preset with half strength and an output."""
    fields = page.fields
    fields.pickers[0].set_path(str(a))
    fields.pickers[1].set_path(str(b))
    settle(page)
    index = fields.preset_combo.findData(preset)
    fields.preset_combo.setCurrentIndex(index)
    fields.high_edit.setText("0.5")
    fields.output.set_path(str(out))
    settle(page)


def picker_paths(pickers: list[ModelPicker]) -> list[str]:
    return [p.path() for p in pickers]
