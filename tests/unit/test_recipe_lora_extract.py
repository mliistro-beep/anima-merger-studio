"""The recipe of a LoRA extraction: schema version 4, read back; the older versions untouched."""

import json
from typing import Any

import pytest

from anima_merger import __version__
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.recipe import (
    MAX_KNOWN_VERSION,
    InvalidRecipe,
    Recipe,
    UnsupportedRecipeVersion,
    parse_any_recipe,
    parse_recipe,
)
from anima_merger.core.recipe_bake import BakeRecipe
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe, build_lora_extract_recipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from tests.unit.recipe_helpers import SHA, make_recipe
from tests.unit.test_recipe_bake import bake_data
from tests.unit.test_recipe_lora_merge import merge_data


def extract_data(**changes: Any) -> dict[str, Any]:
    side = {"file_name": "base.safetensors", "sha256": SHA, "block_count": 28, "prefix": "net."}
    data: dict[str, Any] = {
        "schema_version": 4,
        "operation": "lora_extract",
        "app_version": __version__,
        "base": side,
        "tuned": {
            **side,
            "file_name": "tuned.safetensors",
            "sha256": None,
            "prefix": "model.diffusion_model.",
        },
        "groups": ["attn_mlp", "adaln"],
        "rank": 32,
        "energy_kept": 0.987654,
        "svd": {"method": "mixed", "oversample": 10, "power_iterations": 4, "seed": 20260612},
        "file_format": "kohya",
        "precision": "keep",
    }
    data.update(changes)
    return data


def test_the_recipe_round_trips_in_canonical_json() -> None:
    recipe = LoraExtractRecipe.model_validate(extract_data())
    text = recipe.to_json()
    assert text == json.dumps(
        json.loads(text), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    parsed = parse_any_recipe(text)
    assert parsed == recipe and isinstance(parsed, LoraExtractRecipe)
    assert recipe.to_metadata() == {"anima_merger.recipe": text}
    assert "rank_method" not in json.loads(text)  # a fixed rank writes no rule fields


def test_the_svd_settings_are_read_back() -> None:
    recipe = LoraExtractRecipe.model_validate(extract_data())
    assert (recipe.svd.method, recipe.svd.oversample) == ("mixed", 10)
    assert (recipe.svd.power_iterations, recipe.svd.seed) == (4, 20260612)
    assert json.loads(recipe.to_json())["svd"]["method"] == "mixed"


def test_the_labels_the_method_and_the_rule() -> None:
    recipe = LoraExtractRecipe.model_validate(extract_data())
    assert recipe.source_labels() == (("base", "base.safetensors"), ("tuned", "tuned.safetensors"))
    assert recipe.method == "lora extract"
    assert recipe.rank_rule == RankRule(RankMethod.FIXED, None, 32)
    dynamic = LoraExtractRecipe.model_validate(
        extract_data(rank_method="sv_fro", rank_param=0.95, rank=64)
    )
    assert dynamic.rank_rule == RankRule(RankMethod.SV_FRO, 0.95, 64)
    assert json.loads(dynamic.to_json())["rank_method"] == "sv_fro"


def test_hashes_and_energy_are_added_to_a_copy() -> None:
    recipe = LoraExtractRecipe.model_validate(extract_data(energy_kept=None))
    hashed = recipe.with_hashes(["ab" * 32, "cd" * 32])
    assert (hashed.base.sha256, hashed.tuned.sha256) == ("ab" * 32, "cd" * 32)
    assert (recipe.base.sha256, recipe.tuned.sha256) == (SHA, None)
    assert hashed.with_energy(0.12345678).energy_kept == 0.123457
    assert recipe.with_energy(None).energy_kept is None
    with pytest.raises(InvalidRecipe, match="hashes were given"):
        recipe.with_hashes([None])
    with pytest.raises(InvalidRecipe, match="lowercase hexadecimal"):
        recipe.with_hashes([None, "XY"])
    with pytest.raises(InvalidRecipe, match="0 to 1"):
        recipe.with_energy(1.5)


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": 3},
        {"operation": "lora_merge"},
        {"groups": []},
        {"groups": ["text_encoder"]},
        {"groups": ["attn_mlp", "attn_mlp"]},
        {"groups": ["attn_mlp", "adaln", "llm_adapter", "adaln"]},
        {"groups": "attn_mlp"},
        {"rank": 0},
        {"rank": 4097},
        {"rank": 16.5},
        {"rank": 10**400},
        {"rank": "32"},
        {"rank": True},
        {"rank": None},
        {"rank_method": "sv_cumulative", "rank_param": 0.9},
        {"rank_method": "sv_knee", "rank_param": 1.0},
        {"rank_method": "sv_fro"},
        {"rank_method": "sv_fro", "rank_param": float("nan")},
        {"rank_method": "sv_fro", "rank_param": 10**400},
        {"rank_method": "sv_fro", "rank_param": 1.5},
        {"rank_method": "sv_fro", "rank_param": "high"},
        {"rank_param": 0.5},
        {"energy_kept": 1.5},
        {"energy_kept": -0.1},
        {"energy_kept": float("nan")},
        {"energy_kept": 10**400},
        {"energy_kept": "high"},
        {"file_format": "lycoris"},
        {"svd": None},
        {"svd": "randomized"},
        {"svd": {"method": "fast", "oversample": 10, "power_iterations": 4, "seed": 1}},
        {"svd": {"method": "exact", "oversample": -1, "power_iterations": 4, "seed": 1}},
        {"svd": {"method": "exact", "oversample": 10**400, "power_iterations": 4, "seed": 1}},
        {"svd": {"method": "exact", "oversample": 1.5, "power_iterations": 4, "seed": 1}},
        {"svd": {"method": "exact", "oversample": True, "power_iterations": 4, "seed": 1}},
        {"svd": {"method": "exact", "oversample": 10, "power_iterations": 1001, "seed": 1}},
        {"svd": {"method": "exact", "oversample": 10, "power_iterations": -1, "seed": 1}},
        {"svd": {"method": "exact", "oversample": 10, "power_iterations": 4, "seed": -1}},
        {"svd": {"method": "exact", "oversample": 10, "power_iterations": 4, "seed": 2**64}},
        {"svd": {"method": "exact", "oversample": 10, "power_iterations": 4}},
        {"svd": {"method": "exact", "oversample": 10, "power_iterations": 4, "seed": 1, "x": 1}},
        {"precision": "fp8"},
        {"precision": 16},
        {"extra": 1},
        {"app_version": "a\x00b"},
        {"app_version": "v" * 65},
        {"base": "base.safetensors"},
        {"base": {"file_name": "base.safetensors"}},
        {"tuned": None},
    ],
)
def test_a_damaged_recipe_is_refused_with_a_typed_error(changes: dict[str, Any]) -> None:
    with pytest.raises(InvalidRecipe):
        parse_any_recipe(json.dumps(extract_data(**changes), allow_nan=True))


@pytest.mark.parametrize(
    "change",
    [
        {"file_name": "x" * 300},
        {"file_name": "a/b.safetensors"},
        {"file_name": "a\\b.safetensors"},
        {"file_name": "a\x00b"},
        {"file_name": "a‮b"},
        {"file_name": ""},
        {"file_name": 5},
        {"sha256": "AB" * 32},
        {"sha256": "ab" * 31},
        {"block_count": 30},
        {"block_count": "28"},
        {"prefix": "x."},
        {"extra": 1},
    ],
)
@pytest.mark.parametrize("side", ["base", "tuned"])
def test_a_damaged_checkpoint_entry_is_refused(side: str, change: dict[str, Any]) -> None:
    data = extract_data()
    data[side] = {**data[side], **change}
    with pytest.raises(InvalidRecipe):
        parse_any_recipe(json.dumps(data))


def test_the_two_checkpoints_must_be_of_the_same_generation() -> None:
    data = extract_data()
    data["tuned"] = {**data["tuned"], "block_count": 40}
    with pytest.raises(InvalidRecipe, match="same generation"):
        parse_any_recipe(json.dumps(data))


def test_a_huge_text_is_refused_not_stored() -> None:
    with pytest.raises(InvalidRecipe):
        parse_any_recipe(json.dumps(extract_data(app_version="v" * 10**6)))


def test_a_newer_schema_is_refused_with_the_update_advice() -> None:
    assert MAX_KNOWN_VERSION == 5
    with pytest.raises(UnsupportedRecipeVersion, match="up to 5"):
        parse_any_recipe(json.dumps(extract_data(schema_version=6)))


def test_the_older_versions_are_read_as_before() -> None:
    assert isinstance(parse_any_recipe(make_recipe().to_json()), Recipe)
    bake = BakeRecipe.model_validate(bake_data())
    assert parse_any_recipe(bake.to_json()) == bake
    merge = LoraMergeRecipe.model_validate(merge_data())
    assert parse_any_recipe(merge.to_json()) == merge
    resize = LoraMergeRecipe.model_validate(
        merge_data(operation="lora_resize", loras=merge_data()["loras"][:1])
    )
    assert parse_any_recipe(resize.to_json()) == resize


def test_the_merge_of_checkpoints_reader_refuses_the_extraction_recipe_by_name() -> None:
    with pytest.raises(InvalidRecipe, match="recipe of a LoRA extraction"):
        parse_recipe(LoraExtractRecipe.model_validate(extract_data()).to_json())


def test_the_turbo_check_sees_the_names_in_the_recipe() -> None:
    from anima_merger.core.safety_turbo import _recipe_sign

    recipe = LoraExtractRecipe.model_validate(
        extract_data(base={**extract_data()["base"], "file_name": "x-turbo.safetensors"})
    )
    sign = _recipe_sign(recipe.to_json())
    assert sign is not None and sign.sources == ("x-turbo.safetensors",)


def test_the_builder_raises_a_typed_error_never_a_pydantic_one() -> None:
    assert build_lora_extract_recipe(**extract_data()).rank == 32
    with pytest.raises(InvalidRecipe):
        build_lora_extract_recipe(**extract_data(schema_version=2))
