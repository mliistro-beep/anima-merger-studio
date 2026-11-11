"""The recipe of a LoRA merge: schema version 3, read back; versions 1 and 2 untouched."""

import json
from pathlib import Path
from typing import Any

import pytest

from anima_merger import __version__
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.recipe import (
    MAX_KNOWN_VERSION,
    InvalidRecipe,
    Recipe,
    UnsupportedRecipeVersion,
    parse_any_recipe,
    parse_recipe,
)
from anima_merger.core.recipe_bake import BakeRecipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe, build_lora_merge_recipe
from anima_merger.core.safety_turbo import find_turbo  # noqa: F401 - the recipe feeds it
from anima_merger.core.source_limits import MAX_MERGE_LORAS
from anima_merger.core.weights import BlockWeights
from tests.unit.recipe_helpers import SHA, make_recipe
from tests.unit.test_recipe_bake import bake_data


def merge_data(**changes: Any) -> dict[str, Any]:
    weights = BlockWeights(build_profile(GENERATIONS[28])).with_block(1, 0.5).to_dict()
    lora = {
        "file_name": "style.safetensors",
        "sha256": SHA,
        "strength": -0.5,
        "weights": weights,
        "source_blocks": 28,
        "mapped_blocks": 28,
        "source_assumed": False,
    }
    data: dict[str, Any] = {
        "schema_version": 3,
        "operation": "lora_merge",
        "app_version": __version__,
        "loras": [lora, {**lora, "file_name": "b.safetensors", "sha256": None}],
        "target_blocks": 28,
        "mode": "svd",
        "rank": 16,
        "energy_kept": 0.987654,
        "include_text_encoder": True,
        "metadata": "merged",
        "file_format": "kohya",
        "precision": "keep",
    }
    data.update(changes)
    return data


def test_the_recipe_round_trips_in_canonical_json() -> None:
    recipe = LoraMergeRecipe.model_validate(merge_data())
    text = recipe.to_json()
    assert text == json.dumps(
        json.loads(text), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    assert parse_any_recipe(text) == recipe
    assert recipe.to_metadata() == {"anima_merger.recipe": text}
    assert isinstance(parse_any_recipe(text), LoraMergeRecipe)


def test_labels_method_and_weights() -> None:
    recipe = LoraMergeRecipe.model_validate(merge_data())
    assert recipe.source_labels() == (("LoRA 1", "style.safetensors"), ("LoRA 2", "b.safetensors"))
    assert recipe.method == "lora merge (svd)"
    weights = recipe.block_weights(0, build_profile(GENERATIONS[28]))
    assert weights.weight_for("blocks.1.mlp.layer1.weight") == 0.5


def test_a_concat_recipe_has_no_rank_and_no_energy() -> None:
    recipe = LoraMergeRecipe.model_validate(merge_data(mode="concat", rank=None, energy_kept=None))
    assert recipe.method == "lora merge (concat)"
    with pytest.raises(InvalidRecipe, match="concat mode has no rank"):
        build_lora_merge_recipe(**merge_data(mode="concat"))


def test_hashes_and_energy_are_added_to_a_copy() -> None:
    recipe = LoraMergeRecipe.model_validate(merge_data(energy_kept=None))
    hashed = recipe.with_hashes([None, "cd" * 32])
    assert [lora.sha256 for lora in hashed.loras] == [None, "cd" * 32]
    assert [lora.sha256 for lora in recipe.loras] == [SHA, None]
    assert hashed.with_energy(0.12345678).energy_kept == 0.123457
    with pytest.raises(InvalidRecipe, match="hashes were given"):
        recipe.with_hashes([None])
    with pytest.raises(InvalidRecipe, match="lowercase hexadecimal"):
        recipe.with_hashes([None, "XY"])
    with pytest.raises(InvalidRecipe, match="0 to 1"):
        recipe.with_energy(1.5)


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": 2},
        {"operation": "bake"},
        {"loras": []},
        {"loras": "x"},
        {"target_blocks": 30},
        {"mode": "sum"},
        {"mode": "svd", "rank": None},
        {"rank": 0},
        {"rank": 4097},
        {"rank": 16.5},
        {"energy_kept": 1.5},
        {"energy_kept": -0.1},
        {"energy_kept": float("nan")},
        {"energy_kept": "high"},
        {"include_text_encoder": 1},
        {"metadata": "none"},
        {"file_format": "lycoris"},
        {"precision": "fp8"},
        {"extra": 1},
        {"app_version": "a\x00b"},
        {"target_blocks": 40},  # the LoRAs say 28
    ],
)
def test_a_damaged_recipe_is_refused_with_a_typed_error(changes: dict[str, Any]) -> None:
    with pytest.raises(InvalidRecipe):
        parse_any_recipe(json.dumps(merge_data(**changes), allow_nan=True))


def test_too_many_loras_are_refused() -> None:
    lora = merge_data()["loras"][0]
    with pytest.raises(InvalidRecipe):
        build_lora_merge_recipe(**merge_data(loras=[lora] * (MAX_MERGE_LORAS + 1)))


def test_a_newer_schema_is_refused_with_the_update_advice() -> None:
    assert MAX_KNOWN_VERSION == 3
    with pytest.raises(UnsupportedRecipeVersion, match="up to 3"):
        parse_any_recipe(json.dumps(merge_data(schema_version=4)))


def test_versions_one_and_two_are_read_as_before() -> None:
    merge = make_recipe()
    assert merge.schema_version == 1
    assert isinstance(parse_any_recipe(merge.to_json()), Recipe)
    bake = BakeRecipe.model_validate(bake_data())
    assert bake.schema_version == 2
    assert parse_any_recipe(bake.to_json()) == bake


def test_the_merge_of_checkpoints_reader_refuses_the_other_recipes_by_name() -> None:
    with pytest.raises(InvalidRecipe, match="recipe of a LoRA merge"):
        parse_recipe(LoraMergeRecipe.model_validate(merge_data()).to_json())
    with pytest.raises(InvalidRecipe, match="recipe of a bake"):
        parse_recipe(BakeRecipe.model_validate(bake_data()).to_json())


def test_the_turbo_check_sees_the_names_in_the_recipe(tmp_path: Path) -> None:
    from anima_merger.core.safety_turbo import _recipe_sign

    recipe = LoraMergeRecipe.model_validate(
        merge_data(
            loras=[{**merge_data()["loras"][0], "file_name": "x-turbo-lora.safetensors"}],
        )
    )
    sign = _recipe_sign(recipe.to_json())
    assert sign is not None and sign.sources == ("x-turbo-lora.safetensors",)


def test_the_model_itself_refuses_another_schema_version() -> None:
    with pytest.raises(InvalidRecipe, match="schema_version"):
        build_lora_merge_recipe(**merge_data(schema_version=2))
