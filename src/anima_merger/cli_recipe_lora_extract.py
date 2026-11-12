"""The lines of the `recipe` command for the recipe of a LoRA extraction.

Plain strings only (no printing, no I/O, no torch). Like the other recipes, everything shown goes
through `safe_text`.
"""

from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.core.recipe_bake import BakeCheckpoint
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe

_GROUP_WORDS = {"attn_mlp": "attention and MLP", "adaln": "adaLN", "llm_adapter": "llm_adapter"}


def _checkpoint(label: str, item: BakeCheckpoint) -> str:
    digest = "not hashed" if item.sha256 is None else f"sha256 {item.sha256}"
    return (
        f"{label}: {safe_text(item.file_name)}  {item.block_count} blocks  "
        f"prefix {item.prefix}  {digest}"
    )


_SVD_WORDS = {
    "exact": "exact",
    "randomized": "randomized",
    "mixed": "mixed (exact for small modules, randomized for large ones)",
}


def _kept(recipe: LoraExtractRecipe) -> str:
    if recipe.energy_kept is not None:
        return f"energy kept {recipe.energy_kept:.2%}"
    if recipe.rank_method is None:
        return "energy kept: not recorded for a fixed rank; shown when the extraction ran"
    return "energy kept not measured"


def _svd(recipe: LoraExtractRecipe) -> str:
    svd = recipe.svd
    return (
        f"SVD: {_SVD_WORDS[svd.method]}; oversample {svd.oversample}, "
        f"{svd.power_iterations} power iterations, seed {svd.seed}"
    )


def lora_extract_recipe_lines(recipe: LoraExtractRecipe, path: Path) -> list[str]:
    """The lines to print for the extraction `recipe`, which was read from `path`."""
    return [
        f"Recipe of {safe_text(str(path))}",
        "Operation: LoRA extraction",
        _checkpoint("Base (A)", recipe.base),
        _checkpoint("Tuned (B)", recipe.tuned),
        "Modules: " + ", ".join(_GROUP_WORDS[group] for group in recipe.groups),
        f"Rank: {recipe.rank_rule.describe()}; {_kept(recipe)}",
        _svd(recipe),
        f"Format: {recipe.file_format}",
        f"Precision: {recipe.precision}",
        f"App version: {safe_text(recipe.app_version)} (recipe schema {recipe.schema_version})",
    ]
