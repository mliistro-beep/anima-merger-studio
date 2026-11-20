"""Loading the recipe of a fixed LoRA into the Fix conflict form (no Qt).

`load_recipe` reads only the header of the file (the same reading the other pages use), checks
that the recipe is the one of a conflict fix (schema 5, `core.recipe_lora_fix`) and looks for the
two LoRAs by name (a recipe holds file names, never folders), first in the folders it is given
(those of the files the user already chose) and then beside the recipe's file; a link is never
taken. A file found by name is not proved to be the same one: the page compares the hashes in the
background (`hash_warning` and `hash_failed_text` of the Merge loader are used as they are). A
generation that the fix only guessed is not put back (the field stays on Automatic, which guesses
the same again). `apply_recipe` puts the result in a form and never touches the output or the
JSON. Every failure is a `RecipeLoadError` whose message says what to do.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from anima_merger.core.compat_verdict import block_ranges
from anima_merger.core.io import short_text
from anima_merger.core.recipe_bake import BakeLora
from anima_merger.core.recipe_lora_fix import LoraFixRecipe
from anima_merger.i18n import t
from anima_merger.viewmodel.compat_fix_form import CompatFixForm
from anima_merger.viewmodel.merge_recipe import (
    RecipeLoadError,
    SourceRef,
    find_source,
    no_recipe_error,
    read_recipe_file,
    source_notes,
)
from anima_merger.viewmodel.rank_numbers import number_text


@dataclass(frozen=True)
class LoadedCompatFixRecipe:
    file: Path
    reference: SourceRef
    fix: SourceRef
    target_blocks: int
    amount: str
    side: str
    directions: str  # "" for all of them
    blocks: str  # "" for every block
    metadata: str
    precision: str
    no_hash: bool
    reference_blocks: str  # "" when the generation was only a guess
    fix_blocks: str

    def sources(self) -> tuple[SourceRef, ...]:
        """The reference, then the LoRA to fix: the pickers of the page in that order."""
        return (self.reference, self.fix)


def _not_a_fix_error(path: Path) -> RecipeLoadError:
    return RecipeLoadError(
        t(
            "The recipe of {name} is not a conflict fix (it is a checkpoint merge, a bake, a "
            "LoRA merge, a LoRA resize or a LoRA extraction), so the Fix conflict page cannot "
            "load it. Open the page that made the file.",
            name=short_text(path.name),
        )
    )


def _ref(role: str, lora: BakeLora, folders: Sequence[Path]) -> SourceRef:
    return SourceRef(role, lora.file_name, find_source(lora.file_name, folders), lora.sha256)


def _made_for(lora: BakeLora) -> str:
    return "" if lora.source_assumed else str(lora.source_blocks)


def load_recipe(path_text: str, search_dirs: Sequence[Path] = ()) -> LoadedCompatFixRecipe:
    """The recipe of the fixed LoRA at `path_text`, with its two LoRAs looked for in
    `search_dirs` first and then beside it."""
    path, recipe = read_recipe_file(path_text)
    if recipe is None:
        raise no_recipe_error(path)
    if not isinstance(recipe, LoraFixRecipe):
        raise _not_a_fix_error(path)
    folders = (*search_dirs, path.parent)
    return LoadedCompatFixRecipe(
        file=path,
        reference=_ref("reference", recipe.reference, folders),
        fix=_ref("LoRA to fix", recipe.fix, folders),
        target_blocks=recipe.target_blocks,
        amount=number_text(recipe.amount),
        side=recipe.side,
        directions="" if recipe.directions == "all" else str(recipe.directions),
        blocks="" if recipe.blocks is None else block_ranges(recipe.blocks),
        metadata=recipe.metadata,
        precision=recipe.precision,
        no_hash=recipe.reference.sha256 is None and recipe.fix.sha256 is None,
        reference_blocks=_made_for(recipe.reference),
        fix_blocks=_made_for(recipe.fix),
    )


def _path_text(ref: SourceRef) -> str:
    return str(ref.path) if ref.path is not None else ""


def apply_recipe(form: CompatFixForm, loaded: LoadedCompatFixRecipe) -> CompatFixForm:
    """`form` with the settings of the recipe. The output file and the JSON are left as they
    were; a file that was not found leaves its field empty, so that no stale file stays there by
    mistake."""
    return replace(
        form,
        reference=_path_text(loaded.reference),
        fix=_path_text(loaded.fix),
        amount=loaded.amount,
        side=loaded.side,
        directions=loaded.directions,
        blocks=loaded.blocks,
        metadata=loaded.metadata,
        precision=loaded.precision,
        no_hash=loaded.no_hash,
        reference_blocks=loaded.reference_blocks,
        fix_blocks=loaded.fix_blocks,
    )


def recipe_message(loaded: LoadedCompatFixRecipe, extra: Sequence[str] = ()) -> str:
    """What was loaded and what the user has to look at, in plain words; `extra` are the lines
    the page adds later (a hash that differs)."""
    lines = [
        t(
            "Loaded the recipe of {name}: {fixed} was fixed against {reference} with amount "
            "{amount}, on the {side} side, for {blocks} blocks.",
            name=short_text(loaded.file.name),
            fixed=short_text(loaded.fix.file_name),
            reference=short_text(loaded.reference.file_name),
            amount=loaded.amount,
            side=loaded.side,
            blocks=loaded.target_blocks,
        )
    ]
    lines.extend(
        source_notes(
            loaded.sources(),
            by_name_hashes=t(
                "The files were found by name only: their hashes are being compared with the "
                "recipe in the background, and a file that differs is told here and next to its "
                "field."
            ),
            by_name_only=t(
                "The files were found by name only, and the recipe holds no hash, so nothing "
                "proves that they are the same files."
            ),
        )
    )
    return " ".join([*lines, *extra])
