"""Loading the recipe of a merged LoRA into the Merge LoRA form (no Qt).

`load_recipe` reads only the header of the file (the same reading the Merge and Bake pages use),
checks that the recipe is the one of a LoRA merge (a LoRA resize has the same schema but is
another operation) and looks for the LoRAs by name (a recipe holds file names, never folders),
first in the folders it is given (those of the files the user already chose) and then beside the
recipe's file; a link is never taken. A file found by name is not proved to be the same one: the
page compares the hashes in the background (`hash_warning` and `hash_failed_text` of the Merge
loader are used as they are). The weights of every LoRA are stored for the generation the merge
ended in (`target_blocks`) and come back as text. `apply_recipe` puts the result in a form and
never touches the output. Every failure is a `RecipeLoadError` whose message says what to do.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import short_text
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_text import format_weights
from anima_merger.i18n import t, tn
from anima_merger.viewmodel.bake_form import BakeLoraRow, weights_is_default
from anima_merger.viewmodel.bake_recipe import LoadedLora, strength_text
from anima_merger.viewmodel.lora_merge_form import FIXED_METHOD, LoraMergeForm
from anima_merger.viewmodel.merge_recipe import (
    RecipeLoadError,
    SourceRef,
    find_source,
    no_recipe_error,
    read_recipe_file,
    source_notes,
)


@dataclass(frozen=True)
class LoadedLoraMergeRecipe:
    file: Path
    loras: tuple[LoadedLora, ...]
    target_blocks: int  # the generation the merge ended in: the layout of every LoRA's weights
    mode: str
    rank: str  # "" for concat
    rank_method: str
    rank_param: str  # "" without a method that takes a number
    no_te: bool
    metadata: str
    file_format: str
    precision: str
    no_hash: bool

    def sources(self) -> tuple[SourceRef, ...]:
        """The LoRAs in order: the order of the fields of the page."""
        return tuple(lora.ref for lora in self.loras)


def _lora_weights(recipe: LoraMergeRecipe, index: int, path: Path) -> str:
    try:
        weights = recipe.block_weights(index, build_profile(GENERATIONS[recipe.target_blocks]))
    except WeightsError as problem:
        raise RecipeLoadError(
            t(
                "The weights of LoRA {number} stored in {name} do not fit the layout of the "
                "merged LoRA ({problem}). The LoRA itself is not affected; write the weights "
                "by hand.",
                number=index + 1,
                name=short_text(path.name),
                problem=problem,
            )
        ) from problem
    text = format_weights(weights)
    return "" if weights_is_default(text) else text


def _not_a_lora_merge_error(path: Path) -> RecipeLoadError:
    return RecipeLoadError(
        t(
            "The recipe of {name} is not a LoRA merge (it is a checkpoint merge, a bake, a LoRA "
            "resize, a LoRA extraction or a conflict fix), so the Merge LoRA page cannot load "
            "it. Open the page that made the file.",
            name=short_text(path.name),
        )
    )


def _number_text(value: float) -> str:
    return str(int(value)) if value == int(value) else repr(float(value))


def load_recipe(path_text: str, search_dirs: Sequence[Path] = ()) -> LoadedLoraMergeRecipe:
    """The recipe of the merged LoRA at `path_text`, with its LoRAs looked for in `search_dirs`
    first and then beside it."""
    path, recipe = read_recipe_file(path_text)
    if recipe is None:
        raise no_recipe_error(path)
    if not isinstance(recipe, LoraMergeRecipe) or recipe.operation != "lora_merge":
        raise _not_a_lora_merge_error(path)
    folders = (*search_dirs, path.parent)
    loras = tuple(
        LoadedLora(
            SourceRef(
                f"LoRA {number}", lora.file_name, find_source(lora.file_name, folders), lora.sha256
            ),
            strength_text(lora.strength),
            _lora_weights(recipe, number - 1, path),
            "" if lora.source_assumed else str(lora.source_blocks),
        )
        for number, lora in enumerate(recipe.loras, start=1)
    )
    dynamic = recipe.rank_method is not None
    return LoadedLoraMergeRecipe(
        file=path,
        loras=loras,
        target_blocks=recipe.target_blocks,
        mode=recipe.mode,
        rank="" if recipe.rank is None else str(recipe.rank),
        rank_method=recipe.rank_method if dynamic and recipe.rank_method else FIXED_METHOD,
        rank_param=_number_text(recipe.rank_param) if recipe.rank_param is not None else "",
        no_te=not recipe.include_text_encoder,
        metadata=recipe.metadata,
        file_format=recipe.file_format,
        precision=recipe.precision,
        no_hash=all(lora.sha256 is None for lora in recipe.loras),
    )


def apply_recipe(form: LoraMergeForm, loaded: LoadedLoraMergeRecipe) -> LoraMergeForm:
    """`form` with the settings of the recipe. The output file is left as it was; a file that was
    not found leaves its field empty, so that no stale file stays there by mistake."""
    rows = tuple(
        BakeLoraRow(
            path=str(item.ref.path) if item.ref.path is not None else "",
            strength=item.strength,
            weights=item.weights,
            source_blocks=item.source_blocks,
        )
        for item in loaded.loras
    )
    return replace(
        form,
        loras=rows,
        mode=loaded.mode,
        rank=loaded.rank,
        rank_method=loaded.rank_method,
        rank_param=loaded.rank_param,
        no_te=loaded.no_te,
        metadata=loaded.metadata,
        file_format=loaded.file_format,
        precision=loaded.precision,
        no_hash=loaded.no_hash,
    )


def recipe_message(loaded: LoadedLoraMergeRecipe, extra: Sequence[str] = ()) -> str:
    """What was loaded and what the user has to look at, in plain words; `extra` are the lines
    the page adds later (a hash that differs)."""
    lines = [
        tn(
            "Loaded the recipe of {name}: {count} LoRA, in the order of the merge. The weights "
            "are loaded exactly as text, for {blocks} blocks.",
            "Loaded the recipe of {name}: {count} LoRAs, in the order of the merge. The weights "
            "are loaded exactly as text, for {blocks} blocks.",
            len(loaded.loras),
            name=short_text(loaded.file.name),
            blocks=loaded.target_blocks,
        )
    ]
    lines.extend(
        source_notes(
            loaded.sources(),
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
