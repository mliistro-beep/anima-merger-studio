"""The Merge LoRA page: combine several LoRAs into a single LoRA file, with weights per block.

A thin page on `OperationPage`, built like the Bake page: the fields are in `lora_merge_fields`,
the checks and the words in `viewmodel/lora_merge_*`. This module gives what is the Merge LoRA
page's own: its fields, its check and job and its texts. There is no checkpoint: see
`lora_merge_fields` for the generation the weights are written for.
"""

from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from anima_merger.core.hashing import sha256_of_file
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.job_tracker import JobEnd
from anima_merger.ui.lora_merge_fields import LoraMergeFields
from anima_merger.ui.operation_page import OperationPage
from anima_merger.ui.recipe_session import RecipeKind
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
from anima_merger.viewmodel.model_summary import FileFacts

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


class LoraMergePage(OperationPage[LoraMergeFields, LoadedLoraMergeRecipe]):
    _invalid_form = InvalidLoraMergeForm

    # -- texts --------------------------------------------------------------------------------

    def _title(self) -> str:
        return t("Merge LoRA")

    def _load_tip(self) -> str:
        return t(
            "Choose a LoRA made by the Merge LoRA page: its LoRAs, strengths and options "
            "are put in the form."
        )

    def _start_tip(self) -> str:
        return t(_START_TIP)

    def _check_help_key(self) -> str:
        return "lora-merge.check"

    def _queued_text(self) -> str:
        return t("The LoRA merge is queued. Follow it in the Queue page.")

    def _recipe_caption(self) -> str:
        return t("Load the recipe of a LoRA")

    # -- form and job -------------------------------------------------------------------------

    def _make_fields(self, context: "PageContext") -> LoraMergeFields:
        return LoraMergeFields(context)

    def _snapshot(self) -> Snapshot:
        return self.fields.current_form(), self.fields.lora_counts(), self.fields.lora_facts()

    @staticmethod
    def _compute(snapshot: Hashable) -> tuple[FormProblem, ...]:
        form, counts, facts = cast(Snapshot, snapshot)
        return validate_form(form, counts, facts)

    def _submission(self, *, check: bool) -> tuple[JobSpec, Path | None]:
        form = self.fields.current_form()
        return lora_merge_job(form, check=check), lora_merge_target(form)

    # -- the end of a job ---------------------------------------------------------------------

    def _check_headline(self, end: JobEnd) -> str:
        return check_headline(end.job)

    def _check_text(self, end: JobEnd) -> str:
        return check_text(end.lines, end.job)

    def _written_file(self, target: Path | None, end: JobEnd) -> Path | None:
        return written_file(target, end.lines, end.job)

    def _start_headline(self, end: JobEnd, written: Path | None) -> str:
        return start_headline(end.job, written)

    # -- recipe -------------------------------------------------------------------------------

    def _source_paths(self) -> Sequence[str]:
        return tuple(row.path for row in self.fields.current_form().loras)

    def _recipe_kind(self) -> RecipeKind[LoadedLoraMergeRecipe]:
        return _RECIPE_KIND

    def _apply_recipe(self, loaded: LoadedLoraMergeRecipe) -> None:
        self.fields.set_form(apply_recipe(self.fields.current_form(), loaded))

    def _hash_file(self, path: Path) -> str:
        return sha256_of_file(path)

    def _recipe_report(self, path: str) -> str:
        return recipe_report(path)
