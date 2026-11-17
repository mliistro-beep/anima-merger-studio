"""The Merge page (F1): merge two or three checkpoints with weights per block.

A thin page: the fields are in `merge_fields`, the checks and the words in `viewmodel/merge_*`,
the life of the jobs in `job_tracker` and the form check (debounced, off the window's thread) in
`debounced_check`. The page asks for a check (`merge --check`, as a job: nothing is written) or a
start, shows the command that is run, follows the job through the queue and, when it ends, says
where the file is (the output that was submitted, confirmed on disk) and offers its recipe. A
recipe can be loaded back into the form; the file is read in a background call, and the sources it
names are compared with their hashes in the background too.
"""

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.hashing import sha256_of_file
from anima_merger.jobs.queue import JobStatus
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.debounced_check import DebouncedCheck
from anima_merger.ui.job_tracker import JobEnd, JobTracker, RunButton, set_run_state
from anima_merger.ui.job_worker import WorkerClosed
from anima_merger.ui.merge_fields import MergeFields
from anima_merger.ui.recipe_dialog import RecipeDialog
from anima_merger.ui.widgets.command_view import CommandView
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.merge_form import InvalidMergeForm, MergeForm, merge_job, merge_target
from anima_merger.viewmodel.merge_recipe import (
    LoadedRecipe,
    apply_recipe,
    block_count_warning,
    hash_failed_text,
    hash_warning,
    load_recipe,
    recipe_message,
    recipe_report,
)
from anima_merger.viewmodel.merge_result import (
    check_headline,
    check_text,
    start_headline,
    written_file,
)
from anima_merger.viewmodel.merge_validation import FormProblem, validate_form
from anima_merger.viewmodel.model_summary import ModelPathError, check_model_path

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

RECIPE_FILTER = "Safetensors models (*.safetensors)"
_CHECKING_TIP = "The form is being checked. Wait a moment."
_FIX_TIP = "Fix what the list above says first."
_RECIPE_TIP = "A recipe is being read. Wait until it is in the form."
_CHECK_TIP = (
    "Run all the safety checks and show what they find, with the size estimate and the disk "
    "space. Nothing is written."
)
_START_TIP = "Queue the merge. It runs in the background: follow it in the Queue page."
_UNEXPECTED = (
    "Something unexpected stopped this ({kind}). Try again; if it happens again, report it."
)
_FORM_UNCHECKED = (
    "The form could not be checked (something unexpected happened). Change a field and try "
    "again; if it happens again, report it."
)

type Snapshot = tuple[MergeForm, tuple[int | None, ...]]


class MergePage(QWidget):
    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = context.language
        self._written: Path | None = None
        self._problems: tuple[FormProblem, ...] = ()
        self._validation_failed = False
        self._recipe: LoadedRecipe | None = None
        self._recipe_notes: dict[str, str] = {}
        self.recipe_dialog: RecipeDialog | None = None
        self.fields = MergeFields(context)
        self.tracker = JobTracker(context.worker, self)
        self._validation = DebouncedCheck(self._snapshot, self._compute, self)
        self._load_call = BackgroundCall(self)
        self._report_call = BackgroundCall(self)
        self._hash_calls = [BackgroundCall(self) for _ in self.fields.pickers]
        self._build()
        self.fields.changed.connect(self._on_fields_changed)
        self._validation.answered.connect(self._on_validated)
        self._validation.failed.connect(self._on_validation_failed)
        self._load_call.done.connect(self._on_loaded)
        self._report_call.done.connect(self._on_report)
        for index, call in enumerate(self._hash_calls):
            call.done.connect(partial(self._on_hash, index))
        self.tracker.lines_added.connect(self._on_lines)
        self.tracker.ended.connect(self._on_ended)
        self.tracker.busy_changed.connect(lambda _busy: self._refresh())
        self._on_fields_changed()

    # -- building -----------------------------------------------------------------------------

    def _build(self) -> None:
        self.todo_label = ProblemList()
        self.load_button = QPushButton("Load recipe...")
        self.load_button.setToolTip(
            "Choose a model made by this app: its method, weights and options are put in the form."
        )
        self.load_button.clicked.connect(self._choose_recipe)
        self.check_button = QPushButton("Check")
        self.check_button.clicked.connect(lambda: self._submit("check"))
        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(lambda: self._submit("start"))
        self._run_buttons = (
            RunButton(self.check_button, _CHECK_TIP),
            RunButton(self.start_button, _START_TIP),
        )
        buttons = QHBoxLayout()
        buttons.addWidget(self.load_button)
        buttons.addWidget(HelpButton("merge.check", self._language))
        buttons.addStretch(1)
        buttons.addWidget(self.check_button)
        buttons.addWidget(self.start_button)
        self.recipe_label = plain_label(wrap=True)
        self.check_headline_label = plain_label(wrap=True, bold=True)
        self.check_view = QPlainTextEdit()
        self.check_view.setReadOnly(True)
        self.check_view.setAccessibleName("Result of the check")
        self.check_view.setMaximumHeight(180)
        self.result_label = plain_label(wrap=True, bold=True)
        self.command_view = CommandView()
        self.show_recipe_button = QPushButton("Show recipe")
        self.show_recipe_button.clicked.connect(self._show_recipe)
        body = QWidget()
        column = QVBoxLayout(body)
        column.addWidget(plain_label("Merge", bold=True))
        column.addWidget(self.fields)
        column.addWidget(self.todo_label)
        column.addLayout(buttons)
        column.addWidget(self.recipe_label)
        column.addWidget(self.check_headline_label)
        column.addWidget(self.check_view)
        column.addWidget(self.result_label)
        column.addWidget(self.command_view)
        column.addWidget(self.show_recipe_button)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        for widget in (self.check_headline_label, self.check_view, self.show_recipe_button):
            widget.setVisible(False)

    # -- what can be done now ------------------------------------------------------------------

    def _snapshot(self) -> Snapshot:
        return self.fields.current_form(), self.fields.block_counts()

    @staticmethod
    def _compute(snapshot: object) -> tuple[FormProblem, ...]:
        form, counts = cast(Snapshot, snapshot)
        return validate_form(form, counts)

    def is_checking_form(self) -> bool:
        """Whether the form is waiting for, or running, its check (the buttons are off then)."""
        return not self._validation.is_idle() or not self._validation.ready()

    def _on_fields_changed(self) -> None:
        self._validation_failed = False
        self._validation.invalidate()
        self._update_recipe_notes()
        self._refresh()

    def _on_validated(self, problems: object) -> None:
        self._problems = cast(tuple[FormProblem, ...], problems)
        self.todo_label.set_problems(problem.text for problem in self._problems)
        self._refresh()

    def _on_validation_failed(self, _problem: object) -> None:
        self._validation_failed = True
        self.todo_label.set_problems([_FORM_UNCHECKED])
        self._refresh()

    def _blocker(self) -> str | None:
        """Why the buttons are off apart from a running job, or None."""
        if self._load_call.is_running():
            return _RECIPE_TIP
        if self._validation_failed:
            return _FIX_TIP
        if not self._validation.ready():
            return _CHECKING_TIP
        return _FIX_TIP if self._problems else None

    def _refresh(self) -> None:
        set_run_state(self._run_buttons, busy=self.tracker.is_busy(), blocker=self._blocker())
        self.load_button.setEnabled(not self._load_call.is_running())

    def _fail(self, text: str) -> None:
        self.result_label.setText(text)
        self.result_label.setStyleSheet(ERROR_STYLE)

    # -- check and start -----------------------------------------------------------------------

    def _submit(self, kind: str) -> None:
        self.result_label.setStyleSheet("")
        form = self.fields.current_form()
        try:
            spec = merge_job(form, check=kind == "check")
            self.tracker.submit(kind, spec, merge_target(form))
        except (InvalidMergeForm, WorkerClosed) as problem:
            self._fail(str(problem))
            return
        if kind == "check":
            self.check_headline_label.setText("Checking... nothing is written.")
            self.check_view.clear()
            for widget in (self.check_headline_label, self.check_view):
                widget.setVisible(True)
        else:
            self._written = None
            self.result_label.setText("The merge is queued. Follow it in the Queue page.")
            self.command_view.show_command(spec.args)
            self.show_recipe_button.setVisible(False)
        self._refresh()

    def _on_lines(self, kind: str, lines: object) -> None:
        if kind == "check":
            self.check_view.appendPlainText("\n".join(cast(list[str], lines)))

    def _on_ended(self, end: JobEnd) -> None:
        if end.kind == "check":
            self.check_headline_label.setText(check_headline(end.job))
            self.check_view.setPlainText(check_text(end.lines, end.job))
        else:
            target = end.context if isinstance(end.context, Path) else None
            written = written_file(target, end.lines, end.job)
            self._written = written if end.job.status is JobStatus.FINISHED else None
            self.result_label.setText(start_headline(end.job, written))
            self.show_recipe_button.setVisible(self._written is not None)
        self._refresh()

    # -- recipe -------------------------------------------------------------------------------

    def _choose_recipe(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Load the recipe of a model", "", RECIPE_FILTER
        )
        if chosen:
            self.load_recipe(chosen)

    def _source_folders(self) -> tuple[Path, ...]:
        """The folders of the models already chosen: the recipe's sources are looked for there
        first."""
        folders: list[Path] = []
        for text in self.fields.current_form().models():
            try:
                folders.append(check_model_path(text).parent)
            except ModelPathError:
                continue
        return tuple(folders)

    def load_recipe(self, path: str) -> None:
        """Read the recipe of the model at `path` in a thread, then fill the form. The form is
        switched off meanwhile, so that nothing typed is overwritten by the answer."""
        folders = self._source_folders()
        self._forget_recipe()
        self.recipe_label.setStyleSheet("")
        self.recipe_label.setText("Reading the recipe...")
        self.fields.setEnabled(False)
        self._load_call.start(lambda: load_recipe(path, folders))
        self._refresh()

    def _forget_recipe(self) -> None:
        self._recipe = None
        self._recipe_notes = {}
        for call in self._hash_calls:
            call.forget()

    def _on_loaded(self, result: object) -> None:
        self.fields.setEnabled(True)
        if isinstance(result, LoadedRecipe):
            self._recipe = result
            form = apply_recipe(self.fields.current_form(), result)
            self.fields.set_form(form, weights_block_count=result.block_count)
            self._show_recipe_text()
            self._start_hash_checks(result)
        else:
            self.recipe_label.setStyleSheet(ERROR_STYLE)
            self.recipe_label.setText(self._problem_text(result, "loading the recipe"))
        self._refresh()

    def _show_recipe_text(self) -> None:
        if self._recipe is not None:
            notes = tuple(text for _, text in sorted(self._recipe_notes.items()))
            self.recipe_label.setText(recipe_message(self._recipe, notes))

    def _start_hash_checks(self, loaded: LoadedRecipe) -> None:
        for call, ref in zip(self._hash_calls, loaded.sources, strict=False):
            if ref.path is not None and ref.sha256 is not None:
                call.start(partial(sha256_of_file, ref.path))

    def _on_hash(self, index: int, result: object) -> None:
        recipe = self._recipe
        ref = recipe.sources[index] if recipe is not None else None
        picker = self.fields.pickers[index]
        if ref is None or ref.path is None or picker.path() != str(ref.path):
            return  # another file is in the field now: the answer is about the old one
        text = (
            hash_failed_text(ref, result)
            if isinstance(result, BaseException)
            else hash_warning(ref, str(result))
        )
        if text is None:
            return
        picker.set_warning(text)
        self._set_note(f"hash-{index}", text)
        self._show_recipe_text()

    def _update_recipe_notes(self) -> None:
        """A source found with another block count than the recipe read is said in the recipe
        message (the weights text is not converted silently); the notes of a field that holds
        another file now are dropped."""
        recipe = self._recipe
        if recipe is None:
            return
        before = dict(self._recipe_notes)
        for index, ref in enumerate(recipe.sources[: len(self.fields.pickers)]):
            picker = self.fields.pickers[index]
            count = picker.block_count()
            same_file = ref.path is not None and picker.path() == str(ref.path)
            warning = block_count_warning(ref, count) if same_file and count is not None else None
            self._set_note(f"count-{index}", warning)
            if not same_file:
                self._set_note(f"hash-{index}", None)
        if self._recipe_notes != before:
            self._show_recipe_text()

    def _set_note(self, key: str, text: str | None) -> None:
        if text is None:
            self._recipe_notes.pop(key, None)
        else:
            self._recipe_notes[key] = text

    @staticmethod
    def _problem_text(result: object, doing: str) -> str:
        if isinstance(result, AnimaMergerError):
            return str(result)
        return _UNEXPECTED.format(kind=doing)

    def _show_recipe(self) -> None:
        if self._written is None:
            return
        path = str(self._written)
        self.show_recipe_button.setEnabled(False)
        self._report_call.start(lambda: recipe_report(path))

    def _on_report(self, result: object) -> None:
        self.show_recipe_button.setEnabled(True)
        if not isinstance(result, str):
            self._fail(self._problem_text(result, "reading the recipe"))
            return
        if self.recipe_dialog is not None:
            self.recipe_dialog.close()
        self.recipe_dialog = RecipeDialog(result, self.window())
        self.recipe_dialog.show()
