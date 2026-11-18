"""The Merge LoRA page: combine several LoRAs into a single LoRA file, with weights per block.

A thin page, built like the Bake page: the fields are in `lora_merge_fields`, the checks and the
words in `viewmodel/lora_merge_*`, the life of the jobs in `job_tracker` and the form check
(debounced, off the window's thread) in `form_gate`. The page asks for a check (`lora-merge
--check`, as a job: nothing is written) or a start, shows the command that is run, follows the job
through the queue and, when it ends, says where the file is (the output that was submitted,
confirmed on disk) and offers its recipe. A recipe can be loaded back into the form; the file is
read in a background call, and the files it names are compared with their hashes in the background
too. There is no checkpoint: see `lora_merge_fields` for the generation the weights are written
for.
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
from anima_merger.ui.lora_merge_fields import LoraMergeFields
from anima_merger.ui.page_texts import (
    check_tip,
    problem_text,
    recipe_tip,
    unexpected_reading_text,
)
from anima_merger.ui.recipe_dialog import RecipeDialog
from anima_merger.ui.recipe_session import RecipeKind, RecipeSession
from anima_merger.ui.widgets.command_view import CommandView
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.lora_merge_form import (
    InvalidLoraMergeForm,
    LoraMergeForm,
    lora_merge_job,
    lora_merge_target,
)
from anima_merger.viewmodel.lora_merge_recipe import (
    LoadedLoraMergeRecipe,
    apply_recipe,
    load_recipe,
    recipe_message,
)
from anima_merger.viewmodel.lora_merge_result import (
    check_headline,
    check_text,
    start_headline,
    written_file,
)
from anima_merger.viewmodel.lora_merge_validation import validate_form
from anima_merger.viewmodel.merge_recipe import (
    recipe_report,
)
from anima_merger.viewmodel.model_summary import FileFacts, ModelPathError, check_model_path

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_START_TIP = N_("Queue the LoRA merge. It runs in the background: follow it in the Queue page.")

type Snapshot = tuple[LoraMergeForm, tuple[int | None, ...], tuple[FileFacts | None, ...]]

_RECIPE_KIND = RecipeKind[LoadedLoraMergeRecipe](
    load=lambda path, folders: load_recipe(path, folders),
    accepts=lambda result: isinstance(result, LoadedLoraMergeRecipe),
    sources=lambda loaded: loaded.sources(),
    message=lambda loaded, notes: recipe_message(loaded, notes),
)


class LoraMergePage(QWidget):
    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = context.language
        self._written: Path | None = None
        self.recipe_dialog: RecipeDialog | None = None
        self.fields = LoraMergeFields(context)
        self.tracker = JobTracker(context.worker, self)
        self._report_call = BackgroundCall(self)
        self._build()
        self.gate = FormGate(self._snapshot, self._compute, self.todo_label, self)
        self.recipe = RecipeSession[LoadedLoraMergeRecipe](
            _RECIPE_KIND,
            folders=self._source_folders,
            pickers=self.fields.pickers,
            apply=self._apply_recipe,
            hasher=lambda path: sha256_of_file(path),
            parent=self,
        )
        self.fields.changed.connect(self._on_fields_changed)
        self.gate.changed.connect(self._refresh)
        self.recipe.message_changed.connect(self._on_recipe_message)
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
                "Choose a LoRA made by the Merge LoRA page: its LoRAs, strengths and options "
                "are put in the form."
            )
        )
        self.load_button.clicked.connect(self._choose_recipe)
        self.check_button = QPushButton(t("Check"))
        self.check_button.clicked.connect(lambda: self._submit("check"))
        self.start_button = QPushButton(t("Start"))
        self.start_button.clicked.connect(lambda: self._submit("start"))
        self._run_buttons = (
            RunButton(self.check_button, check_tip()),
            RunButton(self.start_button, t(_START_TIP)),
        )
        buttons = QHBoxLayout()
        buttons.addWidget(self.load_button)
        buttons.addWidget(HelpButton("lora-merge.check", self._language))
        buttons.addStretch(1)
        buttons.addWidget(self.check_button)
        buttons.addWidget(self.start_button)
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
        body = QWidget()
        column = QVBoxLayout(body)
        column.addWidget(plain_label(t("Merge LoRA"), bold=True))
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
        return self.fields.current_form(), self.fields.lora_counts(), self.fields.lora_facts()

    @staticmethod
    def _compute(snapshot: object) -> tuple[FormProblem, ...]:
        form, counts, facts = cast(Snapshot, snapshot)
        return validate_form(form, counts, facts)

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

    def _refresh(self) -> None:
        set_run_state(self._run_buttons, busy=self.tracker.is_busy(), blocker=self._blocker())
        self.load_button.setEnabled(not self.recipe.is_loading())

    def _fail(self, text: str) -> None:
        self.result_label.setText(text)
        self.result_label.setStyleSheet(ERROR_STYLE)

    # -- check and start -----------------------------------------------------------------------

    def _submit(self, kind: str) -> None:
        self.result_label.setStyleSheet("")
        form = self.fields.current_form()
        try:
            spec = lora_merge_job(form, check=kind == "check")
            self.tracker.submit(kind, spec, lora_merge_target(form))
        except (InvalidLoraMergeForm, WorkerClosed) as problem:
            self._fail(str(problem))
            return
        if kind == "check":
            self.check_headline_label.setText(t("Checking... nothing is written."))
            self.check_view.clear()
            for widget in (self.check_headline_label, self.check_view):
                widget.setVisible(True)
        else:
            self._written = None
            self.result_label.setText(t("The LoRA merge is queued. Follow it in the Queue page."))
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
            self, t("Load the recipe of a LoRA"), "", t("Safetensors models (*.safetensors)")
        )
        if chosen:
            self.load_recipe(chosen)

    def _source_folders(self) -> tuple[Path, ...]:
        """The folders of the files already chosen: the recipe's files are looked for there
        first."""
        form = self.fields.current_form()
        folders: list[Path] = []
        for text in (row.path for row in form.loras):
            try:
                folders.append(check_model_path(text).parent)
            except ModelPathError:
                continue
        return tuple(folders)

    def load_recipe(self, path: str) -> None:
        """Read the recipe of the LoRA at `path` in a thread, then fill the form. The form
        is switched off meanwhile, so that nothing typed is overwritten by the answer."""
        self.recipe.load(path)
        self._refresh()

    def _apply_recipe(self, loaded: LoadedLoraMergeRecipe) -> None:
        self.fields.set_form(apply_recipe(self.fields.current_form(), loaded))

    def _on_recipe_message(self, text: str, is_error: bool) -> None:
        self.recipe_label.setStyleSheet(ERROR_STYLE if is_error else "")
        self.recipe_label.setText(text)

    def _on_recipe_loading(self, loading: bool) -> None:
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
        self.recipe_dialog = RecipeDialog(result, self.window())
        self.recipe_dialog.show()
