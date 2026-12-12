"""The Extract LoRA page: make a LoRA from the difference between two checkpoints.

A thin page on `OperationPage`, built like the Resize LoRA page: the fields are in
`lora_extract_fields`, the checks and the words in `viewmodel/lora_extract_*`. This module gives
what is the Extract LoRA page's own: its fields, its check and job and its texts. Two things come
from the command (`extract`): its `--check` reads the headers only (it is quick, and it cannot
tell the energy kept, which the result of Start says), and the table file (`--csv`) is sent only
with Start, because the command refuses it with `--check`.
"""

from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from anima_merger.core.hashing import sha256_of_file
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.job_tracker import JobEnd
from anima_merger.ui.lora_extract_fields import LoraExtractFields
from anima_merger.ui.operation_page import OperationPage
from anima_merger.ui.recipe_session import RecipeKind
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.lora_extract_form import (
    InvalidLoraExtractForm,
    LoraExtractForm,
    lora_extract_job,
    lora_extract_target,
)
from anima_merger.viewmodel.lora_extract_recipe import (
    LoadedLoraExtractRecipe,
    apply_recipe,
    load_recipe,
    recipe_message,
)
from anima_merger.viewmodel.lora_extract_result import (
    check_headline,
    check_text,
    start_headline,
    written_file,
)
from anima_merger.viewmodel.lora_extract_validation import validate_form
from anima_merger.viewmodel.merge_recipe import recipe_report

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_START_TIP = N_(
    "Queue the LoRA extraction. It reads both checkpoints whole, so it takes a few minutes "
    "(2 or 3 for two 4 GB checkpoints without a GPU). It runs in the background: follow it in "
    "the Queue page."
)
_CHECK_TIP = N_(
    "Read the headers of the two checkpoints and show the modules, the ranks, the size at most "
    "and the disk space, with the safety findings. It takes a moment: no weight is read, so the "
    "energy kept is known only after Start. Nothing is written."
)

type Snapshot = tuple[LoraExtractForm, int | None, int | None]

_RECIPE_KIND = RecipeKind[LoadedLoraExtractRecipe](
    load=lambda path, folders: load_recipe(path, folders),
    accepts=lambda result: isinstance(result, LoadedLoraExtractRecipe),
    sources=lambda loaded: loaded.sources(),
    message=lambda loaded, notes: recipe_message(loaded, notes),
)


class LoraExtractPage(OperationPage[LoraExtractFields, LoadedLoraExtractRecipe]):
    _invalid_form = InvalidLoraExtractForm
    _start_only_fields = frozenset({"csv"})

    # -- texts --------------------------------------------------------------------------------

    def _title(self) -> str:
        return t("Extract LoRA")

    def _load_tip(self) -> str:
        return t(
            "Choose a LoRA made by the Extract LoRA page: its two checkpoints, rank and options "
            "are put in the form."
        )

    def _start_tip(self) -> str:
        return t(_START_TIP)

    def _check_tip(self) -> str:
        return t(_CHECK_TIP)

    def _checking_text(self) -> str:
        return t(
            "Checking... the headers of the two checkpoints are being read. Nothing is written."
        )

    def _check_help_key(self) -> str:
        return "extract.check"

    def _queued_text(self) -> str:
        return t("The LoRA extraction is queued. Follow it in the Queue page.")

    def _recipe_caption(self) -> str:
        return t("Load the recipe of a LoRA")

    # -- form and job -------------------------------------------------------------------------

    def _make_fields(self, context: "PageContext") -> LoraExtractFields:
        return LoraExtractFields(context)

    def _snapshot(self) -> Snapshot:
        fields = self.fields
        return fields.current_form(), fields.base_count(), fields.tuned_count()

    @staticmethod
    def _compute(snapshot: Hashable) -> tuple[FormProblem, ...]:
        form, base_count, tuned_count = cast(Snapshot, snapshot)
        return validate_form(form, base_count, tuned_count)

    def _submission(self, *, check: bool) -> tuple[JobSpec, Path | None]:
        form = self.fields.current_form()
        return lora_extract_job(form, check=check), lora_extract_target(form)

    # -- the end of a job ---------------------------------------------------------------------

    def _check_headline(self, end: JobEnd) -> str:
        return check_headline(end.job)

    def _check_text(self, end: JobEnd) -> str:
        return check_text(end.lines, end.job)

    def _written_file(self, target: Path | None, end: JobEnd) -> Path | None:
        return written_file(target, end.lines, end.job)

    def _start_headline(self, end: JobEnd, written: Path | None) -> str:
        return start_headline(end.job, written, end.spec.args, end.lines)

    # -- recipe -------------------------------------------------------------------------------

    def _source_paths(self) -> Sequence[str]:
        form = self.fields.current_form()
        return (form.base, form.tuned)

    def _recipe_kind(self) -> RecipeKind[LoadedLoraExtractRecipe]:
        return _RECIPE_KIND

    def _apply_recipe(self, loaded: LoadedLoraExtractRecipe) -> None:
        self.fields.set_form(apply_recipe(self.fields.current_form(), loaded))

    def _hash_file(self, path: Path) -> str:
        return sha256_of_file(path)

    def _recipe_report(self, path: str) -> str:
        return recipe_report(path)
