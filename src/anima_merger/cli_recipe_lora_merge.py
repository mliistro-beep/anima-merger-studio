"""The lines of the `recipe` command for the recipe of a LoRA merge or resize.

Plain strings only (no printing, no I/O, no torch). Like the other recipes, everything shown goes
through `safe_text`.
"""

import json
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.recipe_bake import BakeLora
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_text import format_weights


def _digest(sha256: str | None) -> str:
    return "not hashed" if sha256 is None else f"sha256 {sha256}"


def _generation(lora: BakeLora) -> str:
    text = f"made for {lora.source_blocks} blocks"
    if lora.source_blocks != lora.mapped_blocks:
        text += f", remapped to {lora.mapped_blocks} for the merge"
    return text + (" (a guess from its blocks)" if lora.source_assumed else "")


def _weights(recipe: LoraMergeRecipe, index: int) -> str:
    try:
        weights = recipe.block_weights(index, build_profile(GENERATIONS[recipe.target_blocks]))
    except WeightsError:
        raw = json.dumps(dict(recipe.loras[index].weights), sort_keys=True)
        return f"Weights (raw values, they do not fit the merged generation): {safe_text(raw)}"
    return f"Weights: {safe_text(format_weights(weights))}"


def _kept(recipe: LoraMergeRecipe) -> str:
    return "not measured" if recipe.energy_kept is None else f"{recipe.energy_kept:.2%}"


def _mode_lines(recipe: LoraMergeRecipe) -> list[str]:
    if recipe.mode == "concat":
        return ["Mode: concat (the ranks side by side, nothing lost)"]
    if recipe.rank_method is None:
        return [f"Mode: svd to rank {recipe.rank}; energy kept {_kept(recipe)}"]
    return [
        f"Mode: svd with a rank rule; energy kept {_kept(recipe)}",
        f"Rank: {recipe.rank_rule.describe()}",
    ]


def _resize_lines(recipe: LoraMergeRecipe, path: Path) -> list[str]:
    lora = recipe.loras[0]
    return [
        f"Recipe of {safe_text(str(path))}",
        "Operation: LoRA resize",
        f"Generation of the resized LoRA: {recipe.target_blocks} blocks",
        f"Source LoRA: {safe_text(lora.file_name)}  {_generation(lora)}  {_digest(lora.sha256)}",
        f"Rank: {recipe.rank_rule.describe()}; energy kept {_kept(recipe)}",
    ]


def _merge_lines(recipe: LoraMergeRecipe, path: Path) -> list[str]:
    lines = [
        f"Recipe of {safe_text(str(path))}",
        "Operation: lora merge",
        f"Generation of the merged LoRA: {recipe.target_blocks} blocks",
        "LoRAs, in the order given:",
    ]
    for number, lora in enumerate(recipe.loras, start=1):
        lines += [
            f"  LoRA {number}: {safe_text(lora.file_name)}  strength {lora.strength:g}  "
            f"{_generation(lora)}  {_digest(lora.sha256)}",
            f"    {_weights(recipe, number - 1)}",
        ]
    return lines + _mode_lines(recipe)


def lora_merge_recipe_lines(recipe: LoraMergeRecipe, path: Path) -> list[str]:
    """The lines to print for the LoRA merge `recipe`, which was read from `path`."""
    lines = (
        _resize_lines(recipe, path)
        if recipe.operation == "lora_resize"
        else _merge_lines(recipe, path)
    )
    lines += [
        f"Text encoder part: {'included' if recipe.include_text_encoder else 'left out'}",
        f"Metadata option: {recipe.metadata}",
        f"Format: {recipe.file_format}",
        f"Precision: {recipe.precision}",
        f"App version: {safe_text(recipe.app_version)} (recipe schema {recipe.schema_version})",
    ]
    return lines
