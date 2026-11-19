"""Loading the recipe of an extracted LoRA into the Extract LoRA form (no Qt).

`load_recipe` reads only the header of the file (the same reading the other pages use), checks
that the recipe is the one of a LoRA extraction and looks for the two checkpoints by name (a
recipe holds file names, never folders), first in the folders it is given (those of the files the
user already chose) and then beside the recipe's file; a link is never taken. A file found by
name is not proved to be the same one: the page compares the hashes in the background
(`hash_warning` and `hash_failed_text` of the Merge loader are used as they are). The rank the
recipe holds is the rank of a fixed rule, or the most a module may get with another rule.
`apply_recipe` puts the result in a form and never touches the output or the table. Every
failure is a `RecipeLoadError` whose message says what to do.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from anima_merger.core.io import short_text
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
from anima_merger.i18n import t
from anima_merger.viewmodel.lora_extract_form import FIXED_METHOD, LoraExtractForm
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
class LoadedLoraExtractRecipe:
    file: Path
    base: SourceRef
    tuned: SourceRef
    rank: str
    rank_method: str
    rank_param: str  # "" with the fixed method
    adaln: bool
    llm_adapter: bool
    file_format: str
    precision: str
    no_hash: bool

    def sources(self) -> tuple[SourceRef, ...]:
        """The base, then the tuned checkpoint: the order of the fields of the page."""
        return (self.base, self.tuned)

    def same_name(self) -> bool:
        """Whether the two checkpoints of the recipe have the same file name."""
        return self.base.file_name == self.tuned.file_name


def _not_a_lora_extract_error(path: Path) -> RecipeLoadError:
    return RecipeLoadError(
        t(
            "The recipe of {name} is not a LoRA extraction (it is a checkpoint merge, a bake, a "
            "LoRA merge, a LoRA resize or a conflict fix), so the Extract LoRA page cannot load "
            "it. Open the page that made the file.",
            name=short_text(path.name),
        )
    )


def load_recipe(path_text: str, search_dirs: Sequence[Path] = ()) -> LoadedLoraExtractRecipe:
    """The recipe of the extracted LoRA at `path_text`, with its checkpoints looked for in
    `search_dirs` first and then beside it."""
    path, recipe = read_recipe_file(path_text)
    if recipe is None:
        raise no_recipe_error(path)
    if not isinstance(recipe, LoraExtractRecipe):
        raise _not_a_lora_extract_error(path)
    folders = (*search_dirs, path.parent)
    # two checkpoints of the same name (in two folders) would both be found as the same file:
    # the tuned one is left for the user to choose
    same_name = recipe.base.file_name == recipe.tuned.file_name
    refs = tuple(
        SourceRef(
            role,
            checkpoint.file_name,
            None if unfound else find_source(checkpoint.file_name, folders),
            checkpoint.sha256,
            checkpoint.block_count,
        )
        for role, checkpoint, unfound in (
            ("base checkpoint", recipe.base, False),
            ("tuned checkpoint", recipe.tuned, same_name),
        )
    )
    return LoadedLoraExtractRecipe(
        file=path,
        base=refs[0],
        tuned=refs[1],
        rank=str(recipe.rank),
        rank_method=recipe.rank_method or FIXED_METHOD,
        rank_param="" if recipe.rank_param is None else number_text(recipe.rank_param),
        adaln="adaln" in recipe.groups,
        llm_adapter="llm_adapter" in recipe.groups,
        file_format=recipe.file_format,
        precision=recipe.precision,
        no_hash=recipe.base.sha256 is None and recipe.tuned.sha256 is None,
    )


def _path_text(ref: SourceRef) -> str:
    return str(ref.path) if ref.path is not None else ""


def apply_recipe(form: LoraExtractForm, loaded: LoadedLoraExtractRecipe) -> LoraExtractForm:
    """`form` with the settings of the recipe. The output file and the table are left as they
    were; a file that was not found leaves its field empty, so that no stale file stays there
    by mistake."""
    return replace(
        form,
        base=_path_text(loaded.base),
        tuned=_path_text(loaded.tuned),
        rank=loaded.rank,
        rank_method=loaded.rank_method,
        rank_param=loaded.rank_param,
        adaln=loaded.adaln,
        llm_adapter=loaded.llm_adapter,
        file_format=loaded.file_format,
        precision=loaded.precision,
        no_hash=loaded.no_hash,
    )


def _rule_text(loaded: LoadedLoraExtractRecipe) -> str:
    if loaded.rank_method == FIXED_METHOD:
        return t("extracted at rank {rank}", rank=loaded.rank)
    return t(
        "extracted with the rank rule {method} {number}, at most rank {rank} per module",
        method=loaded.rank_method,
        number=loaded.rank_param,
        rank=loaded.rank,
    )


def recipe_message(loaded: LoadedLoraExtractRecipe, extra: Sequence[str] = ()) -> str:
    """What was loaded and what the user has to look at, in plain words; `extra` are the lines
    the page adds later (a hash that differs)."""
    lines = [
        t(
            "Loaded the recipe of {name}: the LoRA was {rule}, from the base {base} and the "
            "tuned {tuned}.",
            name=short_text(loaded.file.name),
            rule=_rule_text(loaded),
            base=short_text(loaded.base.file_name),
            tuned=short_text(loaded.tuned.file_name),
        )
    ]
    if loaded.same_name():
        lines.append(
            t(
                "The two checkpoints of the recipe have the same name, {name}, so they cannot be "
                "told apart by name: the tuned checkpoint was left empty. Choose it by hand.",
                name=short_text(loaded.tuned.file_name),
            )
        )
    lines.extend(
        source_notes(
            # with the same name, the tuned checkpoint is not "not found": it is said above
            (loaded.base,) if loaded.same_name() else loaded.sources(),
            by_name_hashes=t(
                "The files were found by name only: their hashes are being compared with the "
                "recipe in the background, and a file that differs is told here and next to "
                "its field."
            ),
            by_name_only=t(
                "The files were found by name only, and the recipe holds no hashes, so nothing "
                "proves that they are the same files."
            ),
        )
    )
    return " ".join([*lines, *extra])
