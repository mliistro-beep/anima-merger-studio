"""The Fix conflict page: write a LoRA again without the part it has in common with another.

A thin page on `OperationPage`, built like the Resize LoRA page: the fields are in
`compat_fix_fields`, the checks and the words in `viewmodel/compat_fix_*`. This module gives what
is the page's own: its fields, its check and job, its texts and two hand-overs with the
Compatibility page. Its `--check` reads the factors of both LoRAs (so it takes longer than the
checks of most pages) and reports how much of the conflict the fix removes; the JSON report is
sent only with Start, so a check writes nothing (decision of the user, 2026-11-20).

The hand-overs: the Compatibility page opens this one with the two LoRAs of a `fix_conflict`
suggestion (`receive`, through the window, which asks before replacing other files); after a fix
that finished, "Check the pair again" opens the Compatibility page with the reference and the new
LoRA, so that the pair is measured again (decision of the user, 2026-11-20).
"""

from collections.abc import Callable, Hashable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from anima_merger.core.hashing import sha256_of_file
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.compat_fix_fields import CompatFixFields
from anima_merger.ui.job_tracker import JobEnd
from anima_merger.ui.operation_page import OperationPage
from anima_merger.ui.recipe_session import RecipeKind
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_fix_form import (
    CompatFixForm,
    InvalidCompatFixForm,
    compat_fix_job,
    compat_fix_target,
)
from anima_merger.viewmodel.compat_fix_handoff import FixPair, check_again_rows
from anima_merger.viewmodel.compat_fix_recipe import (
    LoadedCompatFixRecipe,
    apply_recipe,
    load_recipe,
    recipe_message,
)
from anima_merger.viewmodel.compat_fix_result import (
    check_headline,
    check_text,
    start_headline,
    written_file,
)
from anima_merger.viewmodel.compat_fix_validation import FileState, validate_form
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.merge_recipe import recipe_report
from anima_merger.viewmodel.preview_handoff import LoraHandoff, fixed_handoff

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_START_TIP = N_(
    "Queue the conflict fix. It runs in the background: follow it in the Queue page. The JSON "
    "report, if you chose one, is written too."
)
_CHECK_TIP = N_(
    "Read the factors of both LoRAs and show how much of the conflict the fix would remove, how "
    "much of the LoRA to fix remains and the exact size of the file. It takes longer than the "
    "Check of most pages, because it reads both files. Nothing is written: the JSON report, if "
    "you chose one, is written by Start."
)
_CHECK_AGAIN_TIP = N_(
    "Open the Compatibility page with the reference and the new LoRA, to measure the pair again. "
    "They replace the LoRAs now in its list (it asks first when that list has other files)."
)
_PREVIEW_TIP = N_(
    "Open the Preview page in Image mode with the reference and the new LoRA at strength 1, to "
    "make a test image. They replace the LoRAs now in its list (it asks first when that list has "
    "other files); nothing starts by itself."
)

type Snapshot = tuple[CompatFixForm, FileState, FileState]

_RECIPE_KIND = RecipeKind[LoadedCompatFixRecipe](
    load=lambda path, folders: load_recipe(path, folders),
    accepts=lambda result: isinstance(result, LoadedCompatFixRecipe),
    sources=lambda loaded: loaded.sources(),
    message=lambda loaded, notes: recipe_message(loaded, notes),
)


class CompatFixPage(OperationPage[CompatFixFields, LoadedCompatFixRecipe]):
    _invalid_form = InvalidCompatFixForm

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        self._check_in_compat: Callable[[tuple[BakeLoraRow, ...]], str] = context.check_in_compat
        self._loras_in_preview: Callable[[LoraHandoff], str] = context.loras_in_preview
        self._started: CompatFixForm | None = None  # the form of the last start accepted
        self._pending: CompatFixForm | None = None  # the form of a start being submitted
        super().__init__(context, parent)

    # -- texts --------------------------------------------------------------------------------

    def _title(self) -> str:
        return t("Fix conflict")

    def _load_tip(self) -> str:
        return t(
            "Choose a LoRA made by the Fix conflict page: its two LoRAs and options are put in "
            "the form."
        )

    def _start_tip(self) -> str:
        return t(_START_TIP)

    def _check_tip(self) -> str:
        return t(_CHECK_TIP)

    def _checking_text(self) -> str:
        return t("Checking... the factors of both LoRAs are being read. Nothing is written.")

    def _check_help_key(self) -> str:
        return "compat-fix.check"

    def _queued_text(self) -> str:
        return t("The conflict fix is queued. Follow it in the Queue page.")

    def _recipe_caption(self) -> str:
        return t("Load the recipe of a fixed LoRA")

    # -- form and job -------------------------------------------------------------------------

    def _make_fields(self, context: "PageContext") -> CompatFixFields:
        return CompatFixFields(context)

    def _snapshot(self) -> Snapshot:
        fields = self.fields
        return fields.current_form(), fields.reference_state(), fields.fix_state()

    @staticmethod
    def _compute(snapshot: Hashable) -> tuple[FormProblem, ...]:
        form, reference, fix = cast(Snapshot, snapshot)
        return validate_form(form, reference, fix)

    def _submission(self, *, check: bool) -> tuple[JobSpec, Path | None]:
        form = self.fields.current_form()
        job = compat_fix_job(form, check=check)
        if not check:
            self._pending = form  # kept as the form of the start only once the queue took it
        return job, compat_fix_target(form)

    def _check_blocker(self, start_blocker: str | None) -> str | None:
        """Check never sends the JSON report, so a problem of that field alone (a name taken by
        the last Start, for example) blocks Start only."""
        problems = self.gate.problems()
        if start_blocker is None or self.recipe.is_loading() or not problems:
            return start_blocker
        return None if all(problem.field == "json" for problem in problems) else start_blocker

    # -- the end of a job ---------------------------------------------------------------------

    def _check_headline(self, end: JobEnd) -> str:
        return check_headline(end.job)

    def _check_text(self, end: JobEnd) -> str:
        return check_text(end.lines, end.job)

    def _written_file(self, target: Path | None, end: JobEnd) -> Path | None:
        return written_file(target, end.lines, end.job)

    def _start_headline(self, end: JobEnd, written: Path | None) -> str:
        return start_headline(end.job, written, end.spec.args)

    def _result_extras(self) -> Sequence[QWidget]:
        self.check_again_button = QPushButton(t("Check the pair again"))
        self.check_again_button.setToolTip(t(_CHECK_AGAIN_TIP))
        self.check_again_button.clicked.connect(self.check_again)
        self.check_again_box = QWidget()
        line = QHBoxLayout(self.check_again_box)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(self.check_again_button)
        line.addWidget(HelpButton("compat-fix.limit.check-again", self._language))
        self.preview_button = QPushButton(t("Try in the Preview"))
        self.preview_button.setToolTip(t(_PREVIEW_TIP))
        self.preview_button.clicked.connect(self.send_to_preview)
        line.addWidget(self.preview_button)
        line.addWidget(HelpButton("compat-fix.limit.preview", self._language))
        line.addStretch(1)
        self.check_again_box.setVisible(False)
        self.check_again_label = plain_label(wrap=True)
        return (self.check_again_box, self.check_again_label)

    def _written_changed(self) -> None:
        if self._written is None and self._pending is not None:  # a start was just queued
            self._started, self._pending = self._pending, None
        self.check_again_box.setVisible(self._written is not None)
        self.check_again_label.clear()

    # -- the hand-overs -----------------------------------------------------------------------

    def check_again(self) -> None:
        """Open the Compatibility page with the reference and the LoRA just written; say why
        when nothing was changed."""
        if self._written is None or self._started is None:
            return
        rows = check_again_rows(self._started, self._written)
        self.check_again_label.setText(self._check_in_compat(rows))

    def send_to_preview(self) -> None:
        """Open the Preview page with the reference and the LoRA just written; say why when
        nothing was changed."""
        if self._written is None or self._started is None:
            return
        sent = fixed_handoff(self._started, self._written)
        self.check_again_label.setText(self._loras_in_preview(sent))

    def refusal(self) -> str:
        """Why a hand-over cannot fill the form now (a recipe is being read into it, and would
        put its own LoRAs back), or ""."""
        if not self.recipe.is_loading():
            return ""
        return t(
            "The Fix conflict page is reading a recipe, which would put its own LoRAs back. "
            "Wait until the recipe is in the form, then press the button again."
        )

    def receive(self, pair: FixPair) -> None:
        """Fill the two LoRAs from the Compatibility page; the caller checked `refusal` first."""
        self.fields.receive(pair)

    # -- recipe -------------------------------------------------------------------------------

    def _source_paths(self) -> Sequence[str]:
        form = self.fields.current_form()
        return (form.reference, form.fix)

    def _recipe_kind(self) -> RecipeKind[LoadedCompatFixRecipe]:
        return _RECIPE_KIND

    def _apply_recipe(self, loaded: LoadedCompatFixRecipe) -> None:
        self.fields.set_form(apply_recipe(self.fields.current_form(), loaded))

    def _hash_file(self, path: Path) -> str:
        return sha256_of_file(path)

    def _recipe_report(self, path: str) -> str:
        return recipe_report(path)
