"""The lines of the `recipe` command for the recipe of a LoRA merge (LoRAs merged into one LoRA).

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


def _mode_line(recipe: LoraMergeRecipe) -> str:
    if recipe.mode == "concat":
        return "Mode: concat (the ranks side by side, nothing lost)"
    kept = "not measured" if recipe.energy_kept is None else f"{recipe.energy_kept:.2%}"
    return f"Mode: svd to rank {recipe.rank}; energy kept {kept}"


def lora_merge_recipe_lines(recipe: LoraMergeRecipe, path: Path) -> list[str]:
    """The lines to print for the LoRA merge `recipe`, which was read from `path`."""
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
    lines += [
        _mode_line(recipe),
        f"Text encoder part: {'included' if recipe.include_text_encoder else 'left out'}",
        f"Metadata option: {recipe.metadata}",
        f"Format: {recipe.file_format}",
        f"Precision: {recipe.precision}",
        f"App version: {safe_text(recipe.app_version)} (recipe schema {recipe.schema_version})",
    ]
    return lines
