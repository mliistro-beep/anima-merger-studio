"""The Resize LoRA page: lower the rank of a LoRA with a fixed rank or one that follows the module.

A thin page on `OperationPage`, built like the Merge LoRA page: the fields are in
`lora_resize_fields`, the checks and the words in `viewmodel/lora_resize_*`. This module gives what
is the Resize LoRA page's own: its fields, its check and job and its texts. Two things differ from
the other pages, both from the command (`lora-resize`): its `--check` reads the factors of the LoRA
(so it takes longer than the checks of the other pages, and it reports the energy the new rank
keeps), and the table file (`--csv`) is sent only with Start: a check writes nothing, so it can be
repeated with another rank.
"""

from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from anima_merger.core.hashing import sha256_of_file
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.job_tracker import JobEnd
from anima_merger.ui.lora_resize_fields import LoraResizeFields
from anima_merger.ui.operation_page import OperationPage
from anima_merger.ui.recipe_session import RecipeKind
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.lora_resize_form import (
    InvalidLoraResizeForm,
    LoraResizeForm,
    lora_resize_job,
    lora_resize_target,
)
from anima_merger.viewmodel.lora_resize_recipe import (
    LoadedLoraResizeRecipe,
    apply_recipe,
    load_recipe,
    recipe_message,
)
from anima_merger.viewmodel.lora_resize_result import (
    check_headline,
    check_text,
    start_headline,
    written_file,
)
from anima_merger.viewmodel.lora_resize_validation import validate_form
from anima_merger.viewmodel.merge_recipe import recipe_report
from anima_merger.viewmodel.model_summary import FileFacts

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_START_TIP = N_("Queue the LoRA resize. It runs in the background: follow it in the Queue page.")
_CHECK_TIP = N_(
    "Read the factors of the LoRA and show the ranks, the size and the energy the resize would "
    "give, with the safety findings and the disk space. It takes longer than the Check of the "
    "other pages, because it reads the whole file. Nothing is written: the table file, if you "
    "chose one, is written by Start."
)

type Snapshot = tuple[LoraResizeForm, int | None, FileFacts | None]

_RECIPE_KIND = RecipeKind[LoadedLoraResizeRecipe](
    load=lambda path, folders: load_recipe(path, folders),
    accepts=lambda result: isinstance(result, LoadedLoraResizeRecipe),
    sources=lambda loaded: loaded.sources(),
    message=lambda loaded, notes: recipe_message(loaded, notes),
)


class LoraResizePage(OperationPage[LoraResizeFields, LoadedLoraResizeRecipe]):
    _invalid_form = InvalidLoraResizeForm
    _start_only_fields = frozenset({"csv"})

    # -- texts --------------------------------------------------------------------------------

    def _title(self) -> str:
        return t("Resize LoRA")

    def _load_tip(self) -> str:
        return t(
            "Choose a LoRA made by the Resize LoRA page: its LoRA, rank and options are put in "
            "the form."
        )

    def _start_tip(self) -> str:
        return t(_START_TIP)

    def _check_tip(self) -> str:
        return t(_CHECK_TIP)

    def _checking_text(self) -> str:
        return t("Checking... the factors of the LoRA are being read. Nothing is written.")

    def _check_help_key(self) -> str:
        return "lora-resize.check"

    def _queued_text(self) -> str:
        return t("The LoRA resize is queued. Follow it in the Queue page.")

    def _recipe_caption(self) -> str:
        return t("Load the recipe of a LoRA")

    # -- form and job -------------------------------------------------------------------------

    def _make_fields(self, context: "PageContext") -> LoraResizeFields:
        return LoraResizeFields(context)

    def _snapshot(self) -> Snapshot:
        return self.fields.current_form(), self.fields.lora_count(), self.fields.lora_facts()

    @staticmethod
    def _compute(snapshot: Hashable) -> tuple[FormProblem, ...]:
        form, count, facts = cast(Snapshot, snapshot)
        return validate_form(form, count, facts)

    def _submission(self, *, check: bool) -> tuple[JobSpec, Path | None]:
        form = self.fields.current_form()
        return lora_resize_job(form, check=check), lora_resize_target(form)

    # -- the end of a job ---------------------------------------------------------------------

    def _check_headline(self, end: JobEnd) -> str:
        return check_headline(end.job)

    def _check_text(self, end: JobEnd) -> str:
        return check_text(end.lines, end.job)

    def _written_file(self, target: Path | None, end: JobEnd) -> Path | None:
        return written_file(target, end.lines, end.job)

    def _start_headline(self, end: JobEnd, written: Path | None) -> str:
        return start_headline(end.job, written, end.spec.args)

    # -- recipe -------------------------------------------------------------------------------

    def _source_paths(self) -> Sequence[str]:
        return (self.fields.current_form().lora,)

    def _recipe_kind(self) -> RecipeKind[LoadedLoraResizeRecipe]:
        return _RECIPE_KIND

    def _apply_recipe(self, loaded: LoadedLoraResizeRecipe) -> None:
        self.fields.set_form(apply_recipe(self.fields.current_form(), loaded))

    def _hash_file(self, path: Path) -> str:
        return sha256_of_file(path)

    def _recipe_report(self, path: str) -> str:
        return recipe_report(path)
