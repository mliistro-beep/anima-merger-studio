"""The part shared by the pages of an operation with a check, a start and a recipe.

`OperationPage` builds the action row and the result area, wires the form check (`FormGate`), the
jobs (`JobTracker`) and the recipe loading (`RecipeSession`), submits a check or a start, shows
the end of a job and the recipe of the file written. A page (Bake LoRA, Merge LoRA, ...) is a
subclass that gives only what differs, through the hook methods below: its fields, the form
snapshot and its check, the job to run, the words of the result, the recipe functions and its
texts. The hooks are methods, not constructor arguments, so that a page looks up its own module
names (`load_recipe`, `recipe_report`, `sha256_of_file`) when they are called.

A hook that gives a text returns it already translated (`t()` takes a literal or an `N_` constant
of the module that calls it, so the texts stay in the page module).
"""

from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Generic, TypeVar, cast

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.jobs.queue import JobStatus
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.form_gate import FormGate
from anima_merger.ui.job_tracker import JobEnd, JobTracker, RunButton, set_run_state
from anima_merger.ui.job_worker import WorkerClosed
from anima_merger.ui.page_texts import (
    check_tip,
    problem_text,
    recipe_tip,
    unexpected_reading_text,
)
from anima_merger.ui.recipe_dialog import RecipeDialog
from anima_merger.ui.recipe_session import RecipeKind, RecipeSession
from anima_merger.ui.widgets.command_view import CommandView
from anima_merger.ui.widgets.finding_list import FindingList
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.ui.widgets.run_status import RunStatus
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.finding_rows import rows_of_error, rows_of_job
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.model_summary import ModelPathError, check_model_path

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext


class OperationFields(QWidget):
    """What the page needs of its fields widget: the signal and the pickers of a recipe's files.

    It also builds the rows of the form the same way for every page: a subclass sets `PAGE_KEY`
    (the key its fields are registered with in the mode controller, `<page>.<row>`) and, in its
    `__init__`, `_context`, `_grid` (a `QGridLayout` of three columns) and `_rows`.
    """

    changed = Signal()  # any value, or the block count of a file, changed

    PAGE_KEY = ""
    _context: "PageContext"
    _grid: QGridLayout
    _rows: dict[str, list[QWidget]]

    def pickers(self) -> list[ModelPicker]:
        """The pickers in the order of a recipe's files."""
        raise NotImplementedError

    def _row(self, key: str, text: str, widget: QWidget, help_key: str, *, advanced: bool) -> None:
        """A row: a label, the input and a "?" with the card `help_key`, registered with the mode
        controller (shown in Advanced mode only when `advanced`)."""
        label = plain_label(text)
        help_button = HelpButton(help_key, self._context.language)
        row = self._grid.rowCount()
        self._grid.addWidget(label, row, 0)
        self._grid.addWidget(widget, row, 1)
        self._grid.addWidget(help_button, row, 2)
        parts = [label, widget, help_button]
        self._rows[key] = parts
        self._context.modes.register(f"{self.PAGE_KEY}.{key}", parts, advanced=advanced)

    def _note(self, key: str) -> QLabel:
        """A line of words under the fields, shown in both modes while it has a text."""
        label = plain_label(wrap=True)
        self._grid.addWidget(label, self._grid.rowCount(), 1)
        self._rows[key] = [label]
        self._context.modes.register(f"{self.PAGE_KEY}.{key}", [label], advanced=False)
        return label

    def _show_note(self, label: QLabel, text: str) -> None:
        label.setText(text)
        self._context.modes.set_wanted(label, bool(text))


F = TypeVar("F", bound=OperationFields)
R = TypeVar("R")


class OperationPage(QWidget, Generic[F, R]):  # noqa: UP046 - PySide's meta class and PEP 695 do not mix
    # The error of the form that `_submission` raises when a value cannot be written as an option.
    _invalid_form: type[AnimaMergerError] = AnimaMergerError
    # The fields Check never sends: a problem in them alone does not stop it.
    _start_only_fields: frozenset[str] = frozenset()

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = context.language
        self._written: Path | None = None
        self.recipe_dialog: RecipeDialog | None = None
        self.fields: F = self._make_fields(context)
        self.tracker = JobTracker(context.worker, self)
        self._report_call = BackgroundCall(self)
        self._build()
        self.gate = FormGate(self._snapshot, self._compute, self.todo_label, self)
        self.recipe = RecipeSession[R](
            self._recipe_kind(),
            folders=self._source_folders,
            pickers=self.fields.pickers,
            apply=self._apply_recipe,
            hasher=self._hash_file,
            parent=self,
        )
        self.fields.changed.connect(self._on_fields_changed)
        self.gate.changed.connect(self._refresh)
        self.recipe.message_changed.connect(self._on_recipe_message)
        self.recipe.failed.connect(self._on_recipe_failed)
        self.recipe.loading_changed.connect(self._on_recipe_loading)
        self._report_call.done.connect(self._on_report)
        self.tracker.lines_added.connect(self._on_lines)
        self.tracker.ended.connect(self._on_ended)
        self.tracker.busy_changed.connect(lambda _busy: self._refresh())
        self._on_fields_changed()

    # -- hooks: what a page gives ---------------------------------------------------------------

    def _make_fields(self, context: "PageContext") -> F:
        raise NotImplementedError

    def _title(self) -> str:
        raise NotImplementedError

    def _load_tip(self) -> str:
        """The tool tip of the Load recipe button."""
        raise NotImplementedError

    def _start_tip(self) -> str:
        raise NotImplementedError

    def _check_help_key(self) -> str:
        raise NotImplementedError

    def _check_tip(self) -> str:
        """The tool tip of the Check button while it can be used (what the check does)."""
        return check_tip()

    def _checking_text(self) -> str:
        """What the page says while a check runs."""
        return t("Checking... nothing is written.")

    def _queued_text(self) -> str:
        """What the result says once a start is queued."""
        raise NotImplementedError

    def _recipe_caption(self) -> str:
        """The title of the dialog that asks for the file to load the recipe of."""
        raise NotImplementedError

    def _snapshot(self) -> Hashable:
        raise NotImplementedError

    def _compute(self, snapshot: Hashable) -> tuple[FormProblem, ...]:
        raise NotImplementedError

    def _submission(self, *, check: bool) -> tuple[JobSpec, Path | None]:
        """The job to queue and the output it will write; raises `_invalid_form`."""
        raise NotImplementedError

    def _check_headline(self, end: JobEnd) -> str:
        raise NotImplementedError

    def _check_text(self, end: JobEnd) -> str:
        raise NotImplementedError

    def _written_file(self, target: Path | None, end: JobEnd) -> Path | None:
        raise NotImplementedError

    def _start_headline(self, end: JobEnd, written: Path | None) -> str:
        """The result of a start; `self._written` is already set when this is called."""
        raise NotImplementedError

    def _source_paths(self) -> Sequence[str]:
        """The files already chosen: the recipe's files are looked for next to them first."""
        raise NotImplementedError

    def _recipe_kind(self) -> RecipeKind[R]:
        raise NotImplementedError

    def _apply_recipe(self, loaded: R) -> None:
        raise NotImplementedError

    def _hash_file(self, path: Path) -> str:
        raise NotImplementedError

    def _recipe_report(self, path: str) -> str:
        raise NotImplementedError

    def _result_extras(self) -> Sequence[QWidget]:
        """Widgets of the page's own shown under the result of a start (none by default)."""
        return ()

    def _written_changed(self) -> None:
        """Called when the file written by a start changes (`self._written`): a new start
        clears it, a start that ends sets it."""

    # -- building -----------------------------------------------------------------------------

    def _build(self) -> None:
        buttons = self._build_buttons()
        self._build_results()
        self._build_layout(buttons)
        for widget in (self.check_headline_label, self.check_view, self.show_recipe_button):
            widget.setVisible(False)

    def _build_buttons(self) -> QHBoxLayout:
        self.todo_label = ProblemList()
        self.run_status = RunStatus()
        self.load_button = QPushButton(t("Load recipe..."))
        self.load_button.setToolTip(self._load_tip())
        self.load_button.clicked.connect(self._choose_recipe)
        self.check_button = QPushButton(t("Check"))
        self.check_button.clicked.connect(lambda: self._submit("check"))
        self.start_button = QPushButton(t("Start"))
        self.start_button.clicked.connect(lambda: self._submit("start"))
        self._run_buttons = (
            RunButton(self.check_button, self._check_tip()),
            RunButton(self.start_button, self._start_tip()),
        )
        buttons = QHBoxLayout()
        buttons.addWidget(self.load_button)
        buttons.addWidget(HelpButton("app.limit.recipe", self._language))
        buttons.addWidget(HelpButton(self._check_help_key(), self._language))
        buttons.addStretch(1)
        buttons.addWidget(self.run_status)
        buttons.addWidget(self.check_button)
        buttons.addWidget(self.start_button)
        return buttons

    def _build_results(self) -> None:
        self.recipe_label = plain_label(wrap=True)
        self.check_headline_label = plain_label(wrap=True, bold=True)
        self.check_view = QPlainTextEdit()
        self.check_view.setReadOnly(True)
        self.check_view.setAccessibleName(t("Result of the check"))
        self.check_view.setMaximumHeight(180)
        self.result_label = plain_label(wrap=True, bold=True)
        self.command_view = CommandView()
        self.show_recipe_button = QPushButton(t("Show recipe"))
        self.show_recipe_button.clicked.connect(self._show_recipe)
        self.finding_list = FindingList(self._language)

    def _build_layout(self, buttons: QHBoxLayout) -> None:
        body = QWidget()
        column = QVBoxLayout(body)
        column.addWidget(plain_label(self._title(), bold=True))
        column.addWidget(self.fields)
        column.addWidget(self.todo_label)
        column.addLayout(buttons)
        column.addWidget(self.recipe_label)
        column.addWidget(self.check_headline_label)
        column.addWidget(self.check_view)
        column.addWidget(self.finding_list)
        column.addWidget(self.result_label)
        column.addWidget(self.command_view)
        column.addWidget(self.show_recipe_button)
        for widget in self._result_extras():
            column.addWidget(widget)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

    # -- what can be done now ------------------------------------------------------------------

    def is_checking_form(self) -> bool:
        """Whether the form is waiting for, or running, its check (the buttons are off then)."""
        return self.gate.is_checking()

    def _on_fields_changed(self) -> None:
        self.gate.invalidate()
        self.recipe.update_notes()
        self._refresh()

    def _blocker(self) -> str | None:
        """Why the buttons are off apart from a running job, or None."""
        return recipe_tip() if self.recipe.is_loading() else self.gate.blocker()

    def _check_blocker(self, start_blocker: str | None) -> str | None:
        """Why Check is off apart from a running job, given what blocks Start: the same, unless
        every problem is in a field that Check never sends (`_start_only_fields`), such as a
        report file whose name the last Start took."""
        problems = self.gate.problems()
        if start_blocker is None or self.recipe.is_loading() or not problems:
            return start_blocker
        if all(problem.field in self._start_only_fields for problem in problems):
            return None
        return start_blocker

    def _refresh(self) -> None:
        busy = self.tracker.is_busy()
        blocker = self._blocker()
        check, start = self._run_buttons
        set_run_state((check,), busy=busy, blocker=self._check_blocker(blocker))
        set_run_state((start,), busy=busy, blocker=blocker)
        self.run_status.show_state(
            busy=busy, blocker=blocker, problem_count=self.gate.problems_behind(blocker)
        )
        self.load_button.setEnabled(not self.recipe.is_loading())

    def _fail(self, text: str) -> None:
        self.result_label.setText(text)
        self.result_label.setStyleSheet(ERROR_STYLE)

    # -- check and start -----------------------------------------------------------------------

    def _submit(self, kind: str) -> None:
        self.result_label.setStyleSheet("")
        try:
            spec, target = self._submission(check=kind == "check")
            self.tracker.submit(kind, spec, target)
        except (self._invalid_form, WorkerClosed) as problem:
            self._fail(str(problem))
            return
        self.finding_list.clear()
        if kind == "check":
            self.check_headline_label.setText(self._checking_text())
            self.check_view.clear()
            for widget in (self.check_headline_label, self.check_view):
                widget.setVisible(True)
        else:
            self._written = None
            self.result_label.setText(self._queued_text())
            self.command_view.show_command(spec.args)
            self.show_recipe_button.setVisible(False)
            self._written_changed()
        self._refresh()

    def _on_lines(self, kind: str, lines: object) -> None:
        if kind == "check":
            self.check_view.appendPlainText("\n".join(cast(list[str], lines)))

    def _on_ended(self, end: JobEnd) -> None:
        self.finding_list.set_rows(rows_of_job(end.job))
        if end.kind == "check":
            self.check_headline_label.setText(self._check_headline(end))
            self.check_view.setPlainText(self._check_text(end))
        else:
            target = end.context if isinstance(end.context, Path) else None
            written = self._written_file(target, end)
            self._written = written if end.job.status is JobStatus.FINISHED else None
            self.result_label.setText(self._start_headline(end, written))
            self.show_recipe_button.setVisible(self._written is not None)
            self._written_changed()
        self._refresh()

    # -- recipe -------------------------------------------------------------------------------

    def _choose_recipe(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, self._recipe_caption(), "", t("Safetensors models (*.safetensors)")
        )
        if chosen:
            self.load_recipe(chosen)

    def _source_folders(self) -> tuple[Path, ...]:
        """The folders of the files already chosen: the recipe's files are looked for there
        first."""
        folders: list[Path] = []
        for text in self._source_paths():
            try:
                folders.append(check_model_path(text).parent)
            except ModelPathError:
                continue
        return tuple(folders)

    def load_recipe(self, path: str) -> None:
        """Read the recipe of the file at `path` in a thread, then fill the form. The form
        is switched off meanwhile, so that nothing typed is overwritten by the answer."""
        self.recipe.load(path)
        self._refresh()

    def _on_recipe_failed(self, error: object, text: str) -> None:
        if isinstance(error, BaseException):
            self.finding_list.set_rows(rows_of_error(error, text))

    def _on_recipe_message(self, text: str, is_error: bool) -> None:
        self.recipe_label.setStyleSheet(ERROR_STYLE if is_error else "")
        self.recipe_label.setText(text)

    def _on_recipe_loading(self, loading: bool) -> None:
        if loading:  # what the last job or recipe found is not about the new recipe
            self.finding_list.clear()
        self.fields.setEnabled(not loading)
        if not loading:
            self._refresh()

    def _show_recipe(self) -> None:
        if self._written is None:
            return
        path = str(self._written)
        self.show_recipe_button.setEnabled(False)
        self._report_call.start(lambda: self._recipe_report(path))

    def _on_report(self, result: object) -> None:
        self.show_recipe_button.setEnabled(True)
        if not isinstance(result, str):
            self._fail(problem_text(result, unexpected_reading_text()))
            return
        if self.recipe_dialog is not None:
            self.recipe_dialog.close()
        dialog = RecipeDialog(result, self.window())
        dialog.finished.connect(lambda _result: self._forget_recipe_dialog(dialog))
        self.recipe_dialog = dialog
        dialog.show()

    def _forget_recipe_dialog(self, dialog: RecipeDialog) -> None:
        """Qt deletes the window when it closes: it must not be used again."""
        if self.recipe_dialog is dialog:
            self.recipe_dialog = None
