"""The Bake page: apply one or more LoRAs into a checkpoint, with weights per block.

A thin page on `OperationPage`: the fields are in `bake_fields`, the checks and the words in
`viewmodel/bake_*`, the life of the jobs in `job_tracker` and the form check (debounced, off the
window's thread) in `form_gate`. This module gives what is the Bake page's own: its fields, its
check and job, its texts and the end of a start, which also says where the text encoder went.
"""

from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from anima_merger.core.hashing import sha256_of_file
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.bake_fields import BakeFields
from anima_merger.ui.job_tracker import JobEnd
from anima_merger.ui.operation_page import OperationPage
from anima_merger.ui.recipe_session import RecipeKind
from anima_merger.viewmodel.bake_form import (
    BakeForm,
    InvalidBakeForm,
    bake_job,
    bake_target,
)
from anima_merger.viewmodel.bake_recipe import (
    LoadedBakeRecipe,
    apply_recipe,
    load_recipe,
    recipe_message,
)
from anima_merger.viewmodel.bake_result import (
    check_headline,
    check_text,
    start_headline,
    text_encoder_text,
    written_file,
)
from anima_merger.viewmodel.bake_validation import validate_form
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.merge_recipe import (
    recipe_report,
)

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_START_TIP = N_("Queue the bake. It runs in the background: follow it in the Queue page.")

type Snapshot = tuple[BakeForm, int | None, tuple[int | None, ...]]

_RECIPE_KIND = RecipeKind[LoadedBakeRecipe](
    load=lambda path, folders: load_recipe(path, folders),
    accepts=lambda result: isinstance(result, LoadedBakeRecipe),
    sources=lambda loaded: loaded.sources(),
    message=lambda loaded, notes: recipe_message(loaded, notes),
)


class BakePage(OperationPage[BakeFields, LoadedBakeRecipe]):
    _invalid_form = InvalidBakeForm

    # -- texts --------------------------------------------------------------------------------

    def _title(self) -> str:
        return t("Bake LoRA")

    def _load_tip(self) -> str:
        return t(
            "Choose a checkpoint made by the Bake page: its LoRAs, strengths and options "
            "are put in the form."
        )

    def _start_tip(self) -> str:
        return t(_START_TIP)

    def _check_help_key(self) -> str:
        return "bake.check"

    def _queued_text(self) -> str:
        return t("The bake is queued. Follow it in the Queue page.")

    def _recipe_caption(self) -> str:
        return t("Load the recipe of a checkpoint")

    # -- form and job -------------------------------------------------------------------------

    def _make_fields(self, context: "PageContext") -> BakeFields:
        return BakeFields(context)

    def _snapshot(self) -> Snapshot:
        return self.fields.current_form(), self.fields.checkpoint_count(), self.fields.lora_counts()

    @staticmethod
    def _compute(snapshot: Hashable) -> tuple[FormProblem, ...]:
        form, checkpoint_count, lora_counts = cast(Snapshot, snapshot)
        return validate_form(form, checkpoint_count, lora_counts)

    def _submission(self, *, check: bool) -> tuple[JobSpec, Path | None]:
        form = self.fields.current_form()
        return bake_job(form, check=check), bake_target(form)

    # -- the end of a job ---------------------------------------------------------------------

    def _check_headline(self, end: JobEnd) -> str:
        return check_headline(end.job)

    def _check_text(self, end: JobEnd) -> str:
        return check_text(end.lines, end.job)

    def _written_file(self, target: Path | None, end: JobEnd) -> Path | None:
        return written_file(target, end.lines, end.job)

    def _start_headline(self, end: JobEnd, written: Path | None) -> str:
        te_text = text_encoder_text(end.lines) if self._written is not None else ""
        return start_headline(end.job, written, te_text)

    # -- recipe -------------------------------------------------------------------------------

    def _source_paths(self) -> Sequence[str]:
        form = self.fields.current_form()
        return (form.checkpoint, *(row.path for row in form.loras))

    def _recipe_kind(self) -> RecipeKind[LoadedBakeRecipe]:
        return _RECIPE_KIND

    def _apply_recipe(self, loaded: LoadedBakeRecipe) -> None:
        self.fields.set_form(apply_recipe(self.fields.current_form(), loaded))

    def _hash_file(self, path: Path) -> str:
        return sha256_of_file(path)

    def _recipe_report(self, path: str) -> str:
        return recipe_report(path)
