"""Loading the recipe of a resized LoRA into the Resize LoRA form (no Qt).

`load_recipe` reads only the header of the file (the same reading the other pages use), checks
that the recipe is the one of a LoRA resize (a LoRA merge has the same schema but is another
operation) and looks for the LoRA by name (a recipe holds file names, never folders), first in
the folders it is given (that of the file the user already chose) and then beside the recipe's
file; a link is never taken. A file found by name is not proved to be the same one: the page
compares the hash in the background (`hash_warning` and `hash_failed_text` of the Merge loader are
used as they are). The rank the recipe holds is the rank of a fixed rule, or the most a module may
get with another rule; a resize that was run without `--rank` stored the largest rank of the file
there, and that is what comes back. `apply_recipe` puts the result in a form and never touches
the output or the table. Every failure is a `RecipeLoadError` whose message says what to do.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from anima_merger.core.io import short_text
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.i18n import t
from anima_merger.viewmodel.lora_resize_form import FIXED_METHOD, LoraResizeForm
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
class LoadedLoraResizeRecipe:
    file: Path
    lora: SourceRef
    target_blocks: int  # the generation of the result
    rank: str
    rank_method: str
    rank_param: str  # "" with the fixed method
    source_blocks: str  # "" when the generation was only a guess
    no_te: bool
    metadata: str
    file_format: str
    precision: str
    no_hash: bool

    def sources(self) -> tuple[SourceRef, ...]:
        """The LoRA: the one file of the page."""
        return (self.lora,)


def _not_a_lora_resize_error(path: Path) -> RecipeLoadError:
    return RecipeLoadError(
        t(
            "The recipe of {name} is not a LoRA resize (it is a checkpoint merge, a bake, a LoRA "
            "merge, a LoRA extraction or a conflict fix), so the Resize LoRA page cannot load "
            "it. Open the page that made the file.",
            name=short_text(path.name),
        )
    )


def load_recipe(path_text: str, search_dirs: Sequence[Path] = ()) -> LoadedLoraResizeRecipe:
    """The recipe of the resized LoRA at `path_text`, with its LoRA looked for in `search_dirs`
    first and then beside it."""
    path, recipe = read_recipe_file(path_text)
    if recipe is None:
        raise no_recipe_error(path)
    if not isinstance(recipe, LoraMergeRecipe) or recipe.operation != "lora_resize":
        raise _not_a_lora_resize_error(path)
    (lora,) = recipe.loras
    dynamic = recipe.rank_method is not None
    return LoadedLoraResizeRecipe(
        file=path,
        lora=SourceRef(
            "LoRA",
            lora.file_name,
            find_source(lora.file_name, (*search_dirs, path.parent)),
            lora.sha256,
        ),
        target_blocks=recipe.target_blocks,
        rank="" if recipe.rank is None else str(recipe.rank),
        rank_method=recipe.rank_method if dynamic and recipe.rank_method else FIXED_METHOD,
        rank_param="" if recipe.rank_param is None else number_text(recipe.rank_param),
        source_blocks="" if lora.source_assumed else str(lora.source_blocks),
        no_te=not recipe.include_text_encoder,
        metadata=recipe.metadata,
        file_format=recipe.file_format,
        precision=recipe.precision,
        no_hash=lora.sha256 is None,
    )


def apply_recipe(form: LoraResizeForm, loaded: LoadedLoraResizeRecipe) -> LoraResizeForm:
    """`form` with the settings of the recipe. The output file and the table are left as they
    were; a file that was not found leaves its field empty, so that no stale file stays there
    by mistake."""
    return replace(
        form,
        lora=str(loaded.lora.path) if loaded.lora.path is not None else "",
        rank=loaded.rank,
        rank_method=loaded.rank_method,
        rank_param=loaded.rank_param,
        source_blocks=loaded.source_blocks,
        no_te=loaded.no_te,
        metadata=loaded.metadata,
        file_format=loaded.file_format,
        precision=loaded.precision,
        no_hash=loaded.no_hash,
    )


def _rule_text(loaded: LoadedLoraResizeRecipe) -> str:
    if loaded.rank_method == FIXED_METHOD:
        return t("resized to rank {rank}", rank=loaded.rank)
    return t(
        "resized with the rank rule {method} {number}, at most rank {rank} per module",
        method=loaded.rank_method,
        number=loaded.rank_param,
        rank=loaded.rank,
    )


def recipe_message(loaded: LoadedLoraResizeRecipe, extra: Sequence[str] = ()) -> str:
    """What was loaded and what the user has to look at, in plain words; `extra` are the lines
    the page adds later (a hash that differs)."""
    lines = [
        t(
            "Loaded the recipe of {name}: the LoRA was {rule}, for {blocks} blocks.",
            name=short_text(loaded.file.name),
            rule=_rule_text(loaded),
            blocks=loaded.target_blocks,
        )
    ]
    lines.extend(
        source_notes(
            loaded.sources(),
            by_name_hashes=t(
                "The file was found by name only: its hash is being compared with the recipe in "
                "the background, and a file that differs is told here and next to its field."
            ),
            by_name_only=t(
                "The file was found by name only, and the recipe holds no hash, so nothing "
                "proves that it is the same file."
            ),
        )
    )
    return " ".join([*lines, *extra])
