"""The Merge page (F1): merge two or three checkpoints with weights per block.

A thin page: the fields are in `merge_fields`, the checks and the words in `viewmodel/merge_*`,
the life of the jobs in `job_tracker` and the form check (debounced, off the window's thread) in
`debounced_check`. The page asks for a check (`merge --check`, as a job: nothing is written) or a
start, shows the command that is run, follows the job through the queue and, when it ends, says
where the file is (the output that was submitted, confirmed on disk) and offers its recipe. A
recipe can be loaded back into the form; the file is read in a background call, and the sources it
names are compared with their hashes in the background too.
"""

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

from anima_merger.core.hashing import sha256_of_file
from anima_merger.i18n import N_, t
from anima_merger.jobs.queue import JobStatus
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.form_gate import FormGate
from anima_merger.ui.job_tracker import JobEnd, JobTracker, RunButton, set_run_state
from anima_merger.ui.job_worker import WorkerClosed
from anima_merger.ui.merge_fields import MergeFields
from anima_merger.ui.page_texts import (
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
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.ui.widgets.run_status import RunStatus
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.finding_rows import rows_of_error, rows_of_job
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.merge_form import InvalidMergeForm, MergeForm, merge_job, merge_target
from anima_merger.viewmodel.merge_recipe import (
    LoadedRecipe,
    apply_recipe,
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
from anima_merger.viewmodel.merge_validation import validate_form
from anima_merger.viewmodel.model_summary import ModelPathError, check_model_path

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_CHECK_TIP = N_(
    "Run all the safety checks and show what they find, with the size estimate and the disk "
    "space. Nothing is written."
)
_START_TIP = N_("Queue the merge. It runs in the background: follow it in the Queue page.")

type Snapshot = tuple[MergeForm, tuple[int | None, ...]]

_RECIPE_KIND = RecipeKind[LoadedRecipe](
    load=lambda path, folders: load_recipe(path, folders),
    accepts=lambda result: isinstance(result, LoadedRecipe),
    sources=lambda loaded: loaded.sources,
    message=lambda loaded, notes: recipe_message(loaded, notes),
)


class MergePage(QWidget):
    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = context.language
        self._try_in_preview = context.try_in_preview
        self._written: Path | None = None
        self.recipe_dialog: RecipeDialog | None = None
        self.fields = MergeFields(context)
        self.tracker = JobTracker(context.worker, self)
        self._report_call = BackgroundCall(self)
        self._build()
        self.gate = FormGate(self._snapshot, self._compute, self.todo_label, self)
        self.recipe = RecipeSession[LoadedRecipe](
            _RECIPE_KIND,
            folders=self._source_folders,
            pickers=lambda: self.fields.pickers,
            apply=self._apply_recipe,
            hasher=lambda path: sha256_of_file(path),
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

    # -- building -----------------------------------------------------------------------------

    def _build(self) -> None:
        self.todo_label = ProblemList()
        self.load_button = QPushButton(t("Load recipe..."))
        self.load_button.setToolTip(
            t(
                "Choose a model made by this app: its method, weights and options are put in "
                "the form."
            )
        )
        self.load_button.clicked.connect(self._choose_recipe)
        self.check_button = QPushButton(t("Check"))
        self.check_button.clicked.connect(lambda: self._submit("check"))
        self.start_button = QPushButton(t("Start"))
        self.start_button.clicked.connect(lambda: self._submit("start"))
        self._run_buttons = (
            RunButton(self.check_button, t(_CHECK_TIP)),
            RunButton(self.start_button, t(_START_TIP)),
        )
        self.preview_button = QPushButton(t("Try in the Preview"))
        self.preview_button.setToolTip(
            t(
                "Open the Preview page with this merge as a temporary merge: images and grids "
                "are made from it in memory, and nothing is saved."
            )
        )
        self.preview_button.clicked.connect(self.try_in_preview)
        self.preview_label = plain_label(wrap=True)
        self.run_status = RunStatus()
        buttons = QHBoxLayout()
        buttons.addWidget(self.load_button)
        buttons.addWidget(HelpButton("app.limit.recipe", self._language))
        buttons.addWidget(HelpButton("merge.check", self._language))
        buttons.addStretch(1)
        buttons.addWidget(self.preview_button)
        buttons.addWidget(HelpButton("merge.limit.preview", self._language))
        buttons.addWidget(self.run_status)
        buttons.addWidget(self.check_button)
        buttons.addWidget(self.start_button)
        self.recipe_label = plain_label(wrap=True)
        self.check_headline_label = plain_label(wrap=True, bold=True)
        self.check_view = QPlainTextEdit()
        self.check_view.setReadOnly(True)
        self.check_view.setAccessibleName(t("Result of the check"))
        self.check_view.setMaximumHeight(180)
        self.result_label = plain_label(wrap=True, bold=True)
        self.finding_list = FindingList(self._language)
        self.command_view = CommandView()
        self.show_recipe_button = QPushButton(t("Show recipe"))
        self.show_recipe_button.clicked.connect(self._show_recipe)
        body = QWidget()
        column = QVBoxLayout(body)
        column.addWidget(plain_label(t("Merge"), bold=True))
        column.addWidget(self.fields)
        column.addWidget(self.todo_label)
        column.addLayout(buttons)
        column.addWidget(self.preview_label)
        column.addWidget(self.recipe_label)
        column.addWidget(self.check_headline_label)
        column.addWidget(self.check_view)
        column.addWidget(self.finding_list)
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

    def try_in_preview(self) -> None:
        """Hand the merge of the form to the Preview page; say why when nothing was sent."""
        text = self._try_in_preview(self.fields.current_form(), self.fields.block_counts())
        self._say_preview(text)

    def _say_preview(self, text: str) -> None:
        self.preview_label.setText(text)
        self.preview_label.setStyleSheet(ERROR_STYLE if text else "")
        self.preview_label.setVisible(bool(text))

    # -- what can be done now ------------------------------------------------------------------

    def _snapshot(self) -> Snapshot:
        return self.fields.current_form(), self.fields.block_counts()

    @staticmethod
    def _compute(snapshot: object) -> tuple[FormProblem, ...]:
        form, counts = cast(Snapshot, snapshot)
        return validate_form(form, counts)

    def is_checking_form(self) -> bool:
        """Whether the form is waiting for, or running, its check (the buttons are off then)."""
        return self.gate.is_checking()

    def _on_fields_changed(self) -> None:
        self._say_preview("")  # what was said is about the form before
        self.gate.invalidate()
        self.recipe.update_notes()
        self._refresh()

    def _blocker(self) -> str | None:
        """Why the buttons are off apart from a running job, or None."""
        return recipe_tip() if self.recipe.is_loading() else self.gate.blocker()

    def _refresh(self) -> None:
        busy, blocker = self.tracker.is_busy(), self._blocker()
        set_run_state(self._run_buttons, busy=busy, blocker=blocker)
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
        form = self.fields.current_form()
        try:
            spec = merge_job(form, check=kind == "check")
            self.tracker.submit(kind, spec, merge_target(form))
        except (InvalidMergeForm, WorkerClosed) as problem:
            self._fail(str(problem))
            return
        self.finding_list.clear()
        if kind == "check":
            self.check_headline_label.setText(t("Checking... nothing is written."))
            self.check_view.clear()
            for widget in (self.check_headline_label, self.check_view):
                widget.setVisible(True)
        else:
            self._written = None
            self.result_label.setText(t("The merge is queued. Follow it in the Queue page."))
            self.command_view.show_command(spec.args)
            self.show_recipe_button.setVisible(False)
        self._refresh()

    def _on_lines(self, kind: str, lines: object) -> None:
        if kind == "check":
            self.check_view.appendPlainText("\n".join(cast(list[str], lines)))

    def _on_ended(self, end: JobEnd) -> None:
        self.finding_list.set_rows(rows_of_job(end.job))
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
            self, t("Load the recipe of a model"), "", t("Safetensors models (*.safetensors)")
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
        self.recipe.load(path)
        self._refresh()

    def _apply_recipe(self, loaded: LoadedRecipe) -> None:
        form = apply_recipe(self.fields.current_form(), loaded)
        self.fields.set_form(form, weights_block_count=loaded.block_count)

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
        self._report_call.start(lambda: recipe_report(path))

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
