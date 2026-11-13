"""The recipe of a bake: schema version 2, read back, and merge recipes untouched."""

import json
from pathlib import Path
from typing import Any

import pytest

from anima_merger import __version__
from anima_merger.core.arch import GENERATIONS, build_profile, detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.recipe import (
    InvalidRecipe,
    Recipe,
    UnsupportedRecipeVersion,
    parse_any_recipe,
    parse_recipe,
    read_any_recipe,
    read_recipe,
)
from anima_merger.core.recipe_bake import BakeRecipe
from anima_merger.core.safety_turbo import find_turbo
from anima_merger.core.safety_types import LoadedCheckpoint
from anima_merger.core.source_limits import MAX_BAKE_LORAS
from anima_merger.core.weights import BlockWeights
from tests.unit.bake_helpers import bake, default_weights, entry, make_checkpoint, make_lora
from tests.unit.recipe_helpers import SHA, make_recipe


def bake_data(**changes: Any) -> dict[str, Any]:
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
        "schema_version": 2,
        "operation": "bake",
        "app_version": __version__,
        "checkpoint": {
            "file_name": "base.safetensors",
            "sha256": None,
            "block_count": 28,
            "prefix": "net.",
        },
        "loras": [lora],
        "precision": "bf16",
        "output_prefix": "net.",
    }
    data.update(changes)
    return data


def test_a_bake_recipe_round_trips_in_canonical_json() -> None:
    recipe = BakeRecipe.model_validate(bake_data())
    text = recipe.to_json()
    assert text == json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))
    assert parse_any_recipe(text) == recipe
    with pytest.raises(InvalidRecipe) as error:
        parse_recipe(text)  # the function for merge recipes refuses it
    assert "bake" in str(error.value)
    assert recipe.to_metadata() == {"anima_merger.recipe": text}


def test_a_bake_file_is_read_back_with_everything_the_bake_used(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, "base.safetensors", blocks=40)
    lora = make_lora(tmp_path, "style.safetensors", blocks=28)
    weights = default_weights(ckpt).with_block(3, 0.5)
    result, out = bake(tmp_path, ckpt, [entry(ckpt, lora, -0.5, weights)], precision=None)
    with pytest.raises(InvalidRecipe):
        read_recipe(read_header(out))
    recipe = read_any_recipe(read_header(out))
    assert isinstance(recipe, BakeRecipe)
    assert recipe == result.recipe
    assert recipe.operation == "bake" and recipe.schema_version == 2
    assert (recipe.checkpoint.file_name, recipe.checkpoint.block_count) == ("base.safetensors", 40)
    assert recipe.checkpoint.sha256 is not None and len(recipe.loras) == 1
    item = recipe.loras[0]
    assert (item.file_name, item.strength) == ("style.safetensors", -0.5)
    assert (item.source_blocks, item.mapped_blocks, item.source_assumed) == (28, 40, True)
    assert item.weights == weights.to_dict()
    assert recipe.precision == "keep"
    assert recipe.app_version == __version__
    assert str(tmp_path) not in recipe.to_json()
    profile = detect_anima(read_header(ckpt)).profile
    assert recipe.block_weights(0, profile) == weights


def test_a_name_the_recipe_cannot_store_is_recorded_escaped(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = make_lora(tmp_path, "odd‮name.safetensors")
    result, _ = bake(tmp_path, ckpt, [entry(ckpt, lora)])
    assert "‮" not in result.recipe.loras[0].file_name


def test_the_labels_of_the_sources_name_the_checkpoint_and_each_lora() -> None:
    recipe = BakeRecipe.model_validate(bake_data())
    assert recipe.source_labels() == (
        ("checkpoint", "base.safetensors"),
        ("LoRA 1", "style.safetensors"),
    )
    assert recipe.method == "bake"
    merge = make_recipe()
    assert merge.source_labels() == (("A", "a.safetensors"), ("B", "b.safetensors"))


def test_a_newer_schema_is_refused_with_the_update_advice() -> None:
    with pytest.raises(UnsupportedRecipeVersion) as error:
        parse_any_recipe(json.dumps(bake_data(schema_version=6)))
    assert "up to 5" in str(error.value)


def test_a_merge_recipe_is_still_version_one_and_still_read() -> None:
    recipe = make_recipe()
    assert recipe.schema_version == 1
    assert isinstance(parse_any_recipe(recipe.to_json()), Recipe)
    assert parse_recipe(recipe.to_json()) == recipe


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": 1},  # a bake is version 2
        {"operation": "merge"},
        {"loras": []},
        {"loras": "x"},
        {"precision": "fp64"},
        {"output_prefix": "x."},
        {"extra": 1},
        {"checkpoint": {"file_name": "a/b", "sha256": None, "block_count": 28, "prefix": "net."}},
        {"checkpoint": {"file_name": "a", "sha256": "xx", "block_count": 28, "prefix": "net."}},
        {"checkpoint": {"file_name": "a", "sha256": None, "block_count": 30, "prefix": "net."}},
    ],
)
def test_a_damaged_bake_recipe_is_invalid(changes: dict[str, Any]) -> None:
    with pytest.raises(InvalidRecipe):
        parse_any_recipe(json.dumps(bake_data(**changes)))


def _lora(**changes: Any) -> dict[str, Any]:
    return {**bake_data()["loras"][0], **changes}


@pytest.mark.parametrize(
    "changes",
    [
        {"strength": "1"},
        {"strength": None},
        {"source_blocks": 30},
        {"mapped_blocks": 30},
        {"source_blocks": 52, "mapped_blocks": 40},  # a LoRA is never mapped down
        {"source_blocks": 28, "mapped_blocks": 28, "weights": {"block_count": 40}},
        {"weights": {"a": float("nan")}},
        {"source_assumed": "yes"},
        {"sha256": "AB" * 32},
    ],
)
def test_a_damaged_lora_entry_is_invalid(changes: dict[str, Any]) -> None:
    text = json.dumps(bake_data(loras=[_lora(**changes)]))
    with pytest.raises(InvalidRecipe):
        parse_recipe(text)


def test_every_lora_must_be_mapped_to_the_blocks_of_the_checkpoint() -> None:
    with pytest.raises(InvalidRecipe) as error:
        parse_recipe(
            json.dumps(bake_data(loras=[_lora(mapped_blocks=40, weights={"block_count": 40})]))
        )
    assert "checkpoint" in str(error.value)


def test_the_number_of_loras_is_limited() -> None:
    many = [_lora()] * MAX_BAKE_LORAS
    parsed = parse_any_recipe(json.dumps(bake_data(loras=many)))
    assert isinstance(parsed, BakeRecipe) and len(parsed.loras) == MAX_BAKE_LORAS
    with pytest.raises(InvalidRecipe):
        parse_any_recipe(json.dumps(bake_data(loras=[*many, _lora()])))


def test_the_with_hashes_helper_checks_the_count() -> None:
    recipe = BakeRecipe.model_validate(bake_data())
    hashed = recipe.with_hashes(["cd" * 32, "ef" * 32])
    assert hashed.checkpoint.sha256 == "cd" * 32 and hashed.loras[0].sha256 == "ef" * 32
    assert recipe.checkpoint.sha256 is None
    with pytest.raises(InvalidRecipe):
        recipe.with_hashes(["cd" * 32])
    with pytest.raises(InvalidRecipe):
        recipe.with_hashes(["bad", None])


def test_a_turbo_lora_in_a_bake_recipe_marks_the_output_as_derived(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = make_lora(tmp_path, "speed-turbo.safetensors")
    _, out = bake(tmp_path, ckpt, [entry(ckpt, lora)], name="plain.safetensors")
    header = read_header(out)
    sign = find_turbo(LoadedCheckpoint(detect_anima(header), header))
    assert sign is not None and sign.source == "recipe"
    assert sign.sources == ("speed-turbo.safetensors",)


def test_a_bake_recipe_with_another_schema_version_is_invalid_when_validated_directly() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        BakeRecipe.model_validate(bake_data(schema_version=1))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_strength_that_is_not_finite_is_invalid(bad: float) -> None:
    with pytest.raises(InvalidRecipe):
        parse_any_recipe(json.dumps(bake_data(loras=[_lora(strength=bad)])))


@pytest.mark.parametrize("bad", [10**400, -(10**400)])
def test_a_strength_that_is_a_huge_integer_is_invalid_not_an_overflow_error(bad: int) -> None:
    text = json.dumps(bake_data(loras=[_lora(strength=bad)]))
    with pytest.raises(InvalidRecipe):
        parse_any_recipe(text)


def test_build_bake_recipe_raises_invalid_recipe_never_a_pydantic_error() -> None:
    from anima_merger.core.recipe_bake import build_bake_recipe

    with pytest.raises(InvalidRecipe) as error:
        build_bake_recipe(**bake_data(loras=[]))
    assert "bake again" in str(error.value)
    assert build_bake_recipe(**bake_data()).operation == "bake"
