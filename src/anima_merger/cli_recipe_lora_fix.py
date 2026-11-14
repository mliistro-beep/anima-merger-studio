"""The lines of the `recipe` command for the recipe of a conflict fix (schema 5).

Plain strings only (no printing, no I/O, no torch). Like the other recipes, everything shown goes
through `safe_text`.
"""

from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.core.recipe_bake import BakeLora
from anima_merger.core.recipe_lora_fix import LoraFixRecipe

_MATRICES = {"output": "up", "input": "down"}


def _lora(label: str, lora: BakeLora) -> str:
    digest = "not hashed" if lora.sha256 is None else f"sha256 {lora.sha256}"
    guess = " (a guess from its blocks)" if lora.source_assumed else ""
    return (
        f"{label}: {safe_text(lora.file_name)}  made for {lora.source_blocks} blocks{guess}  "
        f"{digest}"
    )


def _blocks(recipe: LoraFixRecipe) -> str:
    if recipe.blocks is None:
        return "every block"
    return ", ".join(str(block) for block in recipe.blocks) + " (the other blocks were copied)"


def lora_fix_recipe_lines(recipe: LoraFixRecipe, path: Path) -> list[str]:
    """The lines to print for the conflict fix `recipe`, which was read from `path`."""
    matrices = _MATRICES[recipe.side]
    return [
        f"Recipe of {safe_text(str(path))}",
        "Operation: LoRA conflict fix",
        f"Generation of the fix: {recipe.target_blocks} blocks (both LoRAs, no remap)",
        _lora("Reference (kept as it is)", recipe.reference),
        _lora("LoRA fixed (written again)", recipe.fix),
        f"Method: {recipe.method} (NP-LoRA, arXiv 2511.11051)",
        f"Side: {recipe.side} (only the {matrices} matrices were changed)",
        f"Amount: {recipe.amount:g}",
        f"Directions: {recipe.directions}",
        f"Blocks: {_blocks(recipe)}",
        f"Metadata option: {recipe.metadata}",
        f"Precision: {recipe.precision}",
        f"App version: {safe_text(recipe.app_version)} (recipe schema {recipe.schema_version})",
    ]
