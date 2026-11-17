"""Loading the recipe of a baked file into the Bake form (no Qt).

`load_recipe` reads only the header of the file (the same reading the Merge page uses), checks
that the recipe is the one of a bake and looks for the checkpoint and the LoRAs by name (a recipe
holds file names, never folders), first in the folders it is given (those of the files the user
already chose) and then beside the recipe's file; a link is never taken. A file found by name is
not proved to be the same one: the page compares the hashes in the background (`hash_warning`,
`hash_failed_text` and `block_count_warning` of the Merge loader are used as they are).
`apply_recipe` puts the result in a form and never touches the output. Every failure is a
`RecipeLoadError` whose message says what to do.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import short_text
from anima_merger.core.recipe_bake import BakeRecipe
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_text import format_weights
from anima_merger.viewmodel.bake_form import BakeForm, BakeLoraRow, weights_is_default
from anima_merger.viewmodel.merge_recipe import (
    DEFAULT_OUTPUT_PREFIX,
    RecipeLoadError,
    SourceRef,
    find_source,
    read_recipe_file,
)


@dataclass(frozen=True)
class LoadedLora:
    ref: SourceRef
    strength: str
    weights: str  # exact text, "" when every block is fully used
    source_blocks: str  # "" when the generation was only a guess of the first bake


@dataclass(frozen=True)
class LoadedBakeRecipe:
    file: Path
    checkpoint: SourceRef
    loras: tuple[LoadedLora, ...]
    block_count: int  # of the checkpoint: the layout the weights are written for
    precision: str
    keep_prefix: bool
    no_hash: bool

    def sources(self) -> tuple[SourceRef, ...]:
        """The checkpoint, then the LoRAs in order: the order of the fields of the page."""
        return (self.checkpoint, *(lora.ref for lora in self.loras))


def strength_text(value: float) -> str:
    """A strength as typed: a whole number without ".0", else the shortest exact text."""
    return str(int(value)) if value == int(value) else repr(float(value))


def _lora_weights(recipe: BakeRecipe, index: int, path: Path) -> str:
    try:
        weights = recipe.block_weights(
            index, build_profile(GENERATIONS[recipe.checkpoint.block_count])
        )
    except WeightsError as problem:
        raise RecipeLoadError(
            f"The weights of LoRA {index + 1} stored in {short_text(path.name)} do not fit the "
            f"layout of the checkpoint ({problem}). The model itself is not affected; write the "
            "weights by hand."
        ) from problem
    text = format_weights(weights)
    return "" if weights_is_default(text) else text


def load_recipe(path_text: str, search_dirs: Sequence[Path] = ()) -> LoadedBakeRecipe:
    """The recipe of the baked checkpoint at `path_text`, with its files looked for in
    `search_dirs` first and then beside it."""
    path, recipe = read_recipe_file(path_text)
    if recipe is None:
        raise RecipeLoadError(
            f"{short_text(path.name)} has no recipe. Only files made by Anima Merger Studio carry "
            "one: this file was made by another tool, or the recipe was removed. Choose a file "
            "made by this app, or fill the form by hand."
        )
    if not isinstance(recipe, BakeRecipe):
        raise RecipeLoadError(
            f"The recipe of {short_text(path.name)} is not a bake (it is a checkpoint merge, a "
            "LoRA merge, a LoRA extraction or a conflict fix), so the Bake page cannot load it. "
            "Open the page that made the file."
        )
    folders = (*search_dirs, path.parent)
    checkpoint = recipe.checkpoint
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
    return LoadedBakeRecipe(
        file=path,
        checkpoint=SourceRef(
            "checkpoint",
            checkpoint.file_name,
            find_source(checkpoint.file_name, folders),
            checkpoint.sha256,
            checkpoint.block_count,
        ),
        loras=loras,
        block_count=checkpoint.block_count,
        precision=recipe.precision,
        keep_prefix=recipe.output_prefix != DEFAULT_OUTPUT_PREFIX,
        no_hash=all(
            digest is None
            for digest in (checkpoint.sha256, *(lora.sha256 for lora in recipe.loras))
        ),
    )


def apply_recipe(form: BakeForm, loaded: LoadedBakeRecipe) -> BakeForm:
    """`form` with the settings of the recipe. The output file and the text encoder folder are
    left as they were; a file that was not found leaves its field empty, so that no stale file
    stays there by mistake."""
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
        checkpoint=str(loaded.checkpoint.path) if loaded.checkpoint.path is not None else "",
        loras=rows,
        precision=loaded.precision,
        keep_prefix=loaded.keep_prefix,
        no_hash=loaded.no_hash,
    )


def recipe_message(loaded: LoadedBakeRecipe, extra: Sequence[str] = ()) -> str:
    """What was loaded and what the user has to look at, in plain words; `extra` are the lines
    the page adds later (a hash that differs, another block count)."""
    lines = [
        f"Loaded the recipe of {short_text(loaded.file.name)}: the checkpoint and "
        f"{len(loaded.loras)} {'LoRA' if len(loaded.loras) == 1 else 'LoRAs'}, in the order they "
        "were applied. The weights are loaded exactly as text."
    ]
    sources = loaded.sources()
    missing = [s.file_name for s in sources if s.path is None]
    if missing:
        names = ", ".join(short_text(name) for name in missing)
        lines.append(
            f"Not found: {names}. Choose those files by hand; the recipe stores only file names."
        )
    found = [s for s in sources if s.path is not None]
    if found and any(s.sha256 is not None for s in found):
        lines.append(
            "The files were found by name only: their hashes are being compared with the recipe "
            "in the background, and a file that differs is told here and next to its field."
        )
    elif found:
        lines.append(
            "The files were found by name only, and the recipe holds no hashes, so nothing "
            "proves that they are the same files."
        )
    return " ".join([*lines, *extra])
