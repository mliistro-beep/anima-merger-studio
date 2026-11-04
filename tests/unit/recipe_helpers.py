"""Helpers of the recipe tests: a valid recipe as plain data, and one built from it."""

import copy
from typing import Any

from anima_merger import __version__
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.recipe import Recipe
from anima_merger.core.weights import BlockWeights

SHA = "ab" * 32


def weights_28() -> BlockWeights:
    profile = build_profile(GENERATIONS[28])
    return BlockWeights(profile, global_weight=0.5).with_block(3, 0.25).with_component("mlp", 0.5)


def recipe_data(**changes: Any) -> dict[str, Any]:
    """A valid recipe as plain data (what the JSON holds); `changes` replace top-level fields."""
    data: dict[str, Any] = {
        "schema_version": 1,
        "app_version": __version__,
        "method": "weighted_sum",
        "sources": [
            {
                "role": "A",
                "file_name": "a.safetensors",
                "sha256": SHA,
                "block_count": 28,
                "prefix": "net.",
            },
            {
                "role": "B",
                "file_name": "b.safetensors",
                "sha256": None,
                "block_count": 28,
                "prefix": "model.diffusion_model.",
            },
        ],
        "weights": weights_28().to_dict(),
        "precision": "keep",
        "output_prefix": "net.",
        "new_blocks": "keep_a",
        "seed": None,
    }
    data.update(copy.deepcopy(changes))
    return data


def make_recipe(**changes: Any) -> Recipe:
    return Recipe.model_validate(recipe_data(**changes))
