"""The text of the `recipe` command: a recipe read back from a file, in plain words.

Plain strings only (no printing, no I/O, no torch). The recipe was validated when it was read,
but everything shown still goes through `safe_text`.
"""

import json
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.cli_op_format import RELIABILITY_OF_METHOD
from anima_merger.cli_recipe_bake import bake_recipe_lines
from anima_merger.cli_recipe_lora_extract import lora_extract_recipe_lines
from anima_merger.cli_recipe_lora_merge import lora_merge_recipe_lines
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.methods_registry import METHODS
from anima_merger.core.recipe import Recipe, RecipeSource
from anima_merger.core.recipe_bake import BakeRecipe
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
from anima_merger.core.recipe_lora_fix import LoraFixRecipe
from anima_merger.core.recipe_lora_merge import AnyRecipe, LoraMergeRecipe
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_text import format_weights

NO_RECIPE = (
    "{path}: this file has no recipe. Only files made by Anima Merger Studio carry one; this "
    "file was made by another tool, or the recipe was removed. The model itself is not "
    "affected"
)


def no_recipe_line(path: Path) -> str:
    return NO_RECIPE.format(path=safe_text(str(path)))


def weights_line(recipe: Recipe) -> str:
    """The weights in the named form, built with the profile of model A; the raw values (still
    shown safely) when they do not fit that profile."""
    block_count = recipe.sources[0].block_count
    try:
        weights = recipe.block_weights(build_profile(GENERATIONS[block_count]))
    except WeightsError:
        raw = json.dumps(dict(recipe.weights), sort_keys=True)
        return (
            "Weights (raw values: they do not fit the layout of model A, so they could not "
            f"be written in the named form): {safe_text(raw)}"
        )
    return f"Weights: {safe_text(format_weights(weights))}"


def _source_line(source: RecipeSource, width: int) -> str:
    digest = "not hashed" if source.sha256 is None else f"sha256 {source.sha256}"
    return (
        f"  {source.role}  {safe_text(source.file_name):<{width}}  "
        f"{source.block_count} blocks  prefix {source.prefix}  {digest}"
    )


def recipe_lines(recipe: AnyRecipe, path: Path) -> list[str]:
    """The lines to print for `recipe` (any kind), which was read from `path`."""
    if isinstance(recipe, BakeRecipe):
        return bake_recipe_lines(recipe, path)
    if isinstance(recipe, LoraMergeRecipe):
        return lora_merge_recipe_lines(recipe, path)
    if isinstance(recipe, LoraExtractRecipe):
        return lora_extract_recipe_lines(recipe, path)
    if isinstance(recipe, LoraFixRecipe):  # the full text of the fix is the job of compat-fix
        return [
            f"Recipe of {safe_text(str(path))}",
            f"Method: {recipe.method_name}",
            *(f"  {label}: {safe_text(name)}" for label, name in recipe.source_labels()),
            f"Side: {recipe.side}; amount: {recipe.amount:g}; directions: {recipe.directions}",
            f"App version: {safe_text(recipe.app_version)} (recipe schema {recipe.schema_version})",
        ]
    info = METHODS[recipe.method]
    width = max(len(safe_text(source.file_name)) for source in recipe.sources)
    return [
        f"Recipe of {safe_text(str(path))}",
        f"Method: {recipe.method}",
        f"{RELIABILITY_OF_METHOD}: {info.reliability}",
        "Sources, in the order of their roles:",
        *(_source_line(source, width) for source in recipe.sources),
        f"Precision: {recipe.precision}",
        f"Output prefix: {recipe.output_prefix}",
        f"New blocks: {recipe.new_blocks}",
        f"Seed: {'none' if recipe.seed is None else recipe.seed}",
        f"App version: {safe_text(recipe.app_version)} (recipe schema {recipe.schema_version})",
        weights_line(recipe),
    ]
