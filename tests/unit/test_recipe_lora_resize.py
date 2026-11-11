"""The recipe of a LoRA resize and of a merge with a rank rule: schema 3, extended."""

import json
from typing import Any

import pytest

from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.recipe import InvalidRecipe, parse_any_recipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe, build_lora_merge_recipe
from tests.unit.test_recipe_lora_merge import merge_data

# A recipe exactly as the code before the rank rules wrote it (a merge with a fixed rank).
OLD_RECIPE = (
    '{"app_version":"0.9.0","energy_kept":0.987654,"file_format":"kohya",'
    '"include_text_encoder":true,"loras":[{"file_name":"style.safetensors","mapped_blocks":28,'
    '"sha256":"abababababababababababababababababababababababababababababababab",'
    '"source_assumed":false,"source_blocks":28,"strength":-0.5,"weights":{"block_count":28,'
    '"blocks":{"blocks.1":0.5},"components":{},"global":1.0,"ranges":[],"tensors":{}}}],'
    '"metadata":"merged","mode":"svd","operation":"lora_merge","precision":"keep","rank":16,'
    '"schema_version":3,"target_blocks":28}'
)


def resize_data(**changes: Any) -> dict[str, Any]:
    data = merge_data(
        operation="lora_resize",
        loras=[merge_data()["loras"][0]],
        rank=32,
        rank_method="sv_fro",
        rank_param=0.95,
        metadata="first",
    )
    data.update(changes)
    return data


def test_a_recipe_written_before_the_rules_still_reads_and_writes_the_same_text() -> None:
    recipe = parse_any_recipe(OLD_RECIPE)
    assert isinstance(recipe, LoraMergeRecipe)
    assert recipe.operation == "lora_merge" and recipe.rank == 16
    assert recipe.rank_method is None and recipe.rank_param is None
    assert recipe.to_json() == OLD_RECIPE
    assert recipe.rank_rule == RankRule(RankMethod.FIXED, None, 16)


def test_a_recipe_without_the_operation_is_a_merge() -> None:
    data = json.loads(OLD_RECIPE)
    del data["operation"]
    recipe = parse_any_recipe(json.dumps(data))
    assert isinstance(recipe, LoraMergeRecipe) and recipe.operation == "lora_merge"


def test_a_resize_recipe_round_trips_with_its_rule() -> None:
    recipe = LoraMergeRecipe.model_validate(resize_data())
    text = recipe.to_json()
    assert parse_any_recipe(text) == recipe
    data = json.loads(text)
    assert data["operation"] == "lora_resize" and data["rank_method"] == "sv_fro"
    assert data["rank_param"] == 0.95 and data["rank"] == 32
    assert recipe.method == "lora resize"
    assert recipe.rank_rule == RankRule(RankMethod.SV_FRO, 0.95, 32)
    assert recipe.source_labels() == (("LoRA 1", "style.safetensors"),)


def test_a_merge_with_a_rule_keeps_the_merge_operation() -> None:
    recipe = LoraMergeRecipe.model_validate(merge_data(rank_method="sv_knee", rank_param=1))
    assert recipe.method == "lora merge (svd)"
    assert recipe.rank_rule == RankRule(RankMethod.SV_KNEE, 1.0, 16)


def test_hashes_and_energy_can_still_be_added() -> None:
    recipe = LoraMergeRecipe.model_validate(resize_data())
    again = recipe.with_hashes(["cd" * 32]).with_energy(0.5)
    assert again.loras[0].sha256 == "cd" * 32 and again.energy_kept == 0.5
    assert again.rank_method == "sv_fro" and again.operation == "lora_resize"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rank_method": "sv_median"}, "rank_method"),
        ({"rank_method": "fixed"}, "rank_method"),
        ({"rank_param": 0.9, "rank_method": None}, "needs a rank method"),
        ({"rank_param": None}, "rank rule is not valid"),
        ({"rank_param": 1.5}, "rank rule is not valid"),
        ({"rank_param": True}, "rank_param"),
        (
            {"mode": "concat", "rank": None, "energy_kept": None, "operation": "lora_merge"},
            "no rank rule",
        ),
        ({"operation": "lora_split"}, "operation"),
        ({"loras": [merge_data()["loras"][0]] * 2}, "one LoRA"),
    ],
)
def test_a_wrong_resize_recipe_is_refused_with_a_typed_error(
    changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(InvalidRecipe, match=message):
        build_lora_merge_recipe(**resize_data(**changes))


def test_a_resize_with_the_concat_mode_is_refused_with_an_explanation() -> None:
    data = resize_data(mode="concat", rank=None, energy_kept=None)
    with pytest.raises(InvalidRecipe, match="a resize has one LoRA and the svd mode"):
        build_lora_merge_recipe(**data)


@pytest.mark.parametrize("field", ["rank_param", "energy_kept"])
@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_an_integer_beyond_float_range_is_an_invalid_recipe_not_an_overflow(
    field: str, huge: int
) -> None:
    text = json.dumps(resize_data(**{field: huge}))
    with pytest.raises(InvalidRecipe):
        parse_any_recipe(text)
