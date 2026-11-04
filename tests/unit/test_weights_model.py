"""BlockWeights: levels, the resolution of the weight of a tensor, validation, immutability."""

import dataclasses
import math
from pathlib import Path

import pytest

from anima_merger.core.arch import SEMANTIC_CONNECTOR, build_profile
from anima_merger.core.weights import (
    MAX_WEIGHT,
    BlockCountMismatch,
    BlockWeights,
    InvalidWeightRange,
    InvalidWeightValue,
    UnknownWeightName,
    WeightsError,
)
from tests.unit.weights_helpers import BLOCK_COUNTS, advice_smoke_check, model_of, profile_of

MLP5 = "blocks.5.mlp.layer1.weight"
SELF5 = "blocks.5.self_attn.q_proj.weight"


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_neutral_weights_give_one_to_every_blended_tensor(blocks: int) -> None:
    profile = profile_of(blocks)
    weights = BlockWeights(profile)
    values = {weights.weight_for(key) for key in profile.tensors if not weights.is_copied(key)}
    assert values == {1.0}


def test_the_global_weight_is_the_default_of_every_block_and_extra() -> None:
    weights = BlockWeights(profile_of(28)).with_global(0.4)
    assert weights.weight_for(SELF5) == 0.4
    assert weights.weight_for("x_embedder.proj.1.weight") == 0.4
    assert weights.weight_for("final_layer.linear.weight") == 0.4


def test_block_and_component_multiply() -> None:
    weights = BlockWeights(profile_of(28)).with_block(5, 0.6).with_component("mlp", 0.5)
    assert weights.weight_for(MLP5) == pytest.approx(0.3)
    assert weights.weight_for(SELF5) == pytest.approx(0.6)
    assert weights.weight_for("blocks.6.mlp.layer1.weight") == pytest.approx(0.5)


def test_component_factor_defaults_to_one_and_is_reported() -> None:
    weights = BlockWeights(profile_of(28)).with_component("adaln", 0.0)
    assert weights.component_factor("mlp") == 1.0
    assert weights.component_factor("adaln") == 0.0
    assert weights.weight_for("blocks.3.adaln_modulation_mlp.1.weight") == 0.0


def test_a_single_tensor_wins_over_block_component_and_global() -> None:
    weights = (
        BlockWeights(profile_of(28))
        .with_global(0.2)
        .with_block(5, 0.6)
        .with_component("mlp", 0.5)
        .with_tensor(MLP5, 0.9)
    )
    assert weights.weight_for(MLP5) == 0.9
    assert weights.weight_for("blocks.5.mlp.layer2.weight") == pytest.approx(0.3)


def test_component_factors_do_not_touch_the_extras() -> None:
    weights = BlockWeights(profile_of(28)).with_global(0.5).with_component("mlp", 0.1)
    assert weights.weight_for("llm_adapter.blocks.0.mlp.0.weight") == 0.5
    assert weights.weight_for("final_layer.adaln_modulation.1.weight") == 0.5


def test_extras_follow_the_global_weight_unless_set() -> None:
    weights = BlockWeights(profile_of(28)).with_global(0.5).with_block("llm_adapter", 0.9)
    assert weights.weight_for("llm_adapter.norm.weight") == 0.9
    assert weights.weight_for("t_embedder.1.linear_1.weight") == 0.5
    assert weights.group_weight("x_embedder") == 0.5
    assert weights.group_weight("llm_adapter") == 0.9


def test_a_range_sits_between_the_global_weight_and_a_single_block() -> None:
    weights = (
        BlockWeights(profile_of(28)).with_global(0.8).with_range(0, 10, 0.3).with_block(4, 0.1)
    )
    assert weights.group_weight("blocks.0") == 0.3
    assert weights.group_weight("blocks.10") == 0.3
    assert weights.group_weight("blocks.11") == 0.8
    assert weights.group_weight("blocks.4") == 0.1
    assert weights.weight_for("blocks.4.self_attn.q_proj.weight") == 0.1


def test_a_range_does_not_touch_the_extras() -> None:
    weights = BlockWeights(profile_of(28)).with_range(0, 27, 0.0)
    assert weights.group_weight("llm_adapter") == 1.0


@pytest.mark.parametrize("blocks", [40, 52])
def test_generation_extras_are_copied_from_a_not_weighted(blocks: int) -> None:
    weights = BlockWeights(profile_of(blocks)).with_global(0.3)
    for key in ("pos_embedder.seq", "pos_embedder.dim_spatial_range"):
        assert weights.is_copied(key)
        assert weights.weight_for(key) is None


def test_28_blocks_has_no_pos_embedder_to_copy() -> None:
    weights = BlockWeights(profile_of(28))
    with pytest.raises(UnknownWeightName):
        weights.weight_for("pos_embedder.seq")


def test_opaque_variant_keys_are_copied_from_a() -> None:
    profile = build_profile(profile_of(52).generation, SEMANTIC_CONNECTOR)
    weights = BlockWeights(profile)
    key = "anima_v2_connector.v2_attentions.0.q.weight"
    assert weights.is_copied(key)
    assert weights.weight_for(key) is None
    assert weights.weight_for("blocks.51.mlp.layer1.weight") == 1.0


def test_key_info_of_a_model_resolves_like_its_canonical_key(tmp_path: Path) -> None:
    model = model_of(tmp_path, 40, connector=False)
    weights = BlockWeights(model.profile).with_block(5, 0.6).with_component("mlp", 0.5)
    by_info = {info.canonical: weights.weight_for(info) for info in model.keys.values()}
    by_key = {canonical: weights.weight_for(canonical) for canonical in by_info}
    assert by_info == by_key
    assert by_info[MLP5] == pytest.approx(0.3)
    assert by_info["pos_embedder.seq"] is None


def test_key_info_of_an_opaque_group_is_copied(tmp_path: Path) -> None:
    model = model_of(tmp_path, 52, connector=True)
    weights = BlockWeights(model.profile)
    opaque = [info for info in model.keys.values() if info.kind == "opaque"]
    assert opaque
    assert all(weights.is_copied(info) and weights.weight_for(info) is None for info in opaque)


def test_the_weights_are_immutable_and_with_returns_new_objects() -> None:
    first = BlockWeights(profile_of(28))
    second = first.with_block(3, 0.5)
    assert first.weight_for("blocks.3.mlp.layer1.weight") == 1.0
    assert second.weight_for("blocks.3.mlp.layer1.weight") == 0.5
    assert second is not first
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.global_weight = 0.0  # type: ignore[misc]


def test_equal_weights_compare_equal_and_hash_equal() -> None:
    one = BlockWeights(profile_of(28)).with_block(3, 0.5).with_block(1, 0.2)
    two = BlockWeights(profile_of(28)).with_block(1, 0.2).with_block(3, 0.5)
    assert one == two
    assert hash(one) == hash(two)
    assert one != one.with_global(0.5)


def test_setting_a_value_again_replaces_it() -> None:
    weights = BlockWeights(profile_of(28)).with_block(3, 0.5).with_block(3, 0.7)
    assert weights.group_weight("blocks.3") == 0.7


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 10.5, -10.01, "0.5", None])
def test_values_that_are_not_finite_or_beyond_the_limit_are_refused(value: object) -> None:
    with pytest.raises(InvalidWeightValue) as info:
        BlockWeights(profile_of(28)).with_global(value)  # type: ignore[arg-type]
    assert advice_smoke_check(str(info.value))


def test_the_limit_is_ten_and_negative_values_are_allowed() -> None:
    weights = BlockWeights(profile_of(28)).with_global(-MAX_WEIGHT).with_block(1, MAX_WEIGHT)
    assert MAX_WEIGHT == 10.0
    assert weights.group_weight("blocks.1") == 10.0
    assert weights.group_weight("blocks.2") == -10.0


def test_the_constructor_validates_its_fields_too() -> None:
    with pytest.raises(InvalidWeightValue):
        BlockWeights(profile_of(28), global_weight=99.0)
    with pytest.raises(InvalidWeightValue):
        BlockWeights(profile_of(28), blocks=(("blocks.1", math.nan),))


def test_a_value_set_twice_through_the_constructor_is_refused() -> None:
    with pytest.raises(WeightsError) as info:
        BlockWeights(profile_of(28), blocks=(("blocks.1", 0.1), ("blocks.1", 0.2)))
    assert "twice" in str(info.value)


@pytest.mark.parametrize("name", ["blocks.28", "blocks.-1", "blocks.x", "pos_embedder", "nope", 28])
def test_an_unknown_block_or_extra_is_refused_with_the_valid_ones(name: object) -> None:
    with pytest.raises(UnknownWeightName) as info:
        BlockWeights(profile_of(28)).with_block(name, 0.5)  # type: ignore[arg-type]
    assert "0 to 27" in str(info.value)
    assert advice_smoke_check(str(info.value))


def test_an_unknown_component_is_refused() -> None:
    with pytest.raises(UnknownWeightName) as info:
        BlockWeights(profile_of(28)).with_component("attention", 0.5)  # type: ignore[arg-type]
    assert "mlp" in str(info.value)
    assert advice_smoke_check(str(info.value))


def test_an_unknown_tensor_key_is_refused() -> None:
    with pytest.raises(UnknownWeightName) as info:
        BlockWeights(profile_of(28)).with_tensor("blocks.5.mlp.layer9.weight", 0.5)
    assert advice_smoke_check(str(info.value))


def test_a_weight_on_a_copied_tensor_is_refused() -> None:
    with pytest.raises(UnknownWeightName) as info:
        BlockWeights(profile_of(40)).with_tensor("pos_embedder.seq", 0.5)
    assert "copied" in str(info.value)
    assert advice_smoke_check(str(info.value))


def test_lookup_of_an_unknown_key_is_a_typed_error_not_a_key_error() -> None:
    with pytest.raises(WeightsError):
        BlockWeights(profile_of(28)).weight_for("does.not.exist")


@pytest.mark.parametrize(
    ("first", "last"), [(5, 4), (-1, 3), (0, 28), (27, 28), (True, 3), (0.5, 3)]
)
def test_a_bad_range_is_refused(first: object, last: object) -> None:
    with pytest.raises(InvalidWeightRange) as info:
        BlockWeights(profile_of(28)).with_range(first, last, 0.5)  # type: ignore[arg-type]
    assert advice_smoke_check(str(info.value))


def test_overlapping_ranges_are_refused_and_touching_ones_are_fine() -> None:
    weights = BlockWeights(profile_of(28)).with_range(0, 9, 0.1)
    with pytest.raises(InvalidWeightRange) as info:
        weights.with_range(9, 12, 0.2)
    assert advice_smoke_check(str(info.value))
    touching = weights.with_range(10, 12, 0.2)
    assert touching.group_weight("blocks.9") == 0.1
    assert touching.group_weight("blocks.10") == 0.2


def test_weights_of_another_block_count_are_refused_with_both_counts() -> None:
    weights = BlockWeights(profile_of(28))
    weights.ensure_for(profile_of(28))
    with pytest.raises(BlockCountMismatch) as info:
        weights.ensure_for(profile_of(40))
    text = str(info.value)
    assert "28" in text
    assert "40" in text
    assert advice_smoke_check(text)


def test_the_same_block_count_of_another_variant_is_accepted() -> None:
    variant = build_profile(profile_of(52).generation, SEMANTIC_CONNECTOR)
    BlockWeights(profile_of(52)).ensure_for(variant)


def test_to_dict_from_dict_round_trip() -> None:
    weights = (
        BlockWeights(profile_of(40))
        .with_global(0.7)
        .with_range(0, 9, 0.3)
        .with_block(12, 0.2)
        .with_block("final_layer", 0.0)
        .with_component("mlp", 0.5)
        .with_tensor(MLP5, 0.9)
    )
    data = weights.to_dict()
    assert data["block_count"] == 40
    assert BlockWeights.from_dict(profile_of(40), data) == weights


def test_from_dict_of_empty_data_gives_neutral_weights() -> None:
    assert BlockWeights.from_dict(profile_of(28), {"block_count": 28}) == BlockWeights(
        profile_of(28)
    )


@pytest.mark.parametrize(
    "data",
    [
        {"block_count": 28, "unknown": 1},
        {"block_count": 28, "global": "x"},
        {"block_count": 28, "blocks": [1, 2]},
        {"block_count": 28, "ranges": "x"},
        {"block_count": 28, "ranges": [{"first": 0, "last": 3}]},
        {"block_count": 28, "ranges": [{"first": 0, "last": 3, "value": 0.1, "extra": 1}]},
        {"block_count": 28, "blocks": {"blocks.99": 0.5}},
        {"block_count": 28, "components": {"mlp": 99}},
        {"block_count": "28"},
        {},
    ],
)
def test_from_dict_refuses_a_damaged_recipe_with_a_typed_error(data: dict[str, object]) -> None:
    with pytest.raises(WeightsError) as info:
        BlockWeights.from_dict(profile_of(28), data)
    assert advice_smoke_check(str(info.value))


def test_from_dict_refuses_another_block_count() -> None:
    with pytest.raises(BlockCountMismatch):
        BlockWeights.from_dict(profile_of(28), BlockWeights(profile_of(40)).to_dict())


def test_all_the_errors_are_weights_errors_and_value_errors() -> None:
    for error in (
        InvalidWeightValue,
        InvalidWeightRange,
        UnknownWeightName,
        BlockCountMismatch,
    ):
        assert issubclass(error, WeightsError)
        assert issubclass(error, ValueError)


def test_a_target_that_is_not_a_key_is_a_typed_error() -> None:
    with pytest.raises(UnknownWeightName):
        BlockWeights(profile_of(28)).weight_for(5)  # type: ignore[arg-type]


def test_an_unknown_key_on_a_profile_with_opaque_groups_is_a_typed_error() -> None:
    profile = build_profile(profile_of(52).generation, SEMANTIC_CONNECTOR)
    with pytest.raises(UnknownWeightName):
        BlockWeights(profile).weight_for("not.a.tensor")


def test_block_groups_is_read_only() -> None:
    from anima_merger.core.weights import block_groups

    with pytest.raises(TypeError):
        block_groups(profile_of(28))["blocks.0"] = 5  # type: ignore[index]
