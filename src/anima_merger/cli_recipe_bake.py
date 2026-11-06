"""The lines of the `recipe` command for the recipe of a bake (LoRAs applied into a checkpoint).

Plain strings only (no printing, no I/O, no torch). Like the merge lines, everything shown goes
through `safe_text`.
"""

import json
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.recipe_bake import BakeLora, BakeRecipe
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_text import format_weights


def _digest(sha256: str | None) -> str:
    return "not hashed" if sha256 is None else f"sha256 {sha256}"


def _generation(lora: BakeLora) -> str:
    text = f"made for {lora.source_blocks} blocks"
    if lora.source_blocks != lora.mapped_blocks:
        text += f", remapped to {lora.mapped_blocks} for the bake"
    return text + (" (a guess from its blocks)" if lora.source_assumed else "")


def _weights(recipe: BakeRecipe, index: int) -> str:
    try:
        weights = recipe.block_weights(
            index, build_profile(GENERATIONS[recipe.checkpoint.block_count])
        )
    except WeightsError:
        raw = json.dumps(dict(recipe.loras[index].weights), sort_keys=True)
        return f"Weights (raw values, they do not fit the checkpoint): {safe_text(raw)}"
    return f"Weights: {safe_text(format_weights(weights))}"


def bake_recipe_lines(recipe: BakeRecipe, path: Path) -> list[str]:
    """The lines to print for the bake `recipe`, which was read from `path`."""
    checkpoint = recipe.checkpoint
    lines = [
        f"Recipe of {safe_text(str(path))}",
        "Operation: bake",
        f"Checkpoint: {safe_text(checkpoint.file_name)}  {checkpoint.block_count} blocks  "
        f"prefix {checkpoint.prefix}  {_digest(checkpoint.sha256)}",
        "LoRAs, in the order they were applied:",
    ]
    for number, lora in enumerate(recipe.loras, start=1):
        lines += [
            f"  LoRA {number}: {safe_text(lora.file_name)}  strength {lora.strength:g}  "
            f"{_generation(lora)}  {_digest(lora.sha256)}",
            f"    {_weights(recipe, number - 1)}",
        ]
    lines += [
        f"Precision: {recipe.precision}",
        f"Output prefix: {recipe.output_prefix}",
        f"App version: {safe_text(recipe.app_version)} (recipe schema {recipe.schema_version})",
    ]
    return lines
