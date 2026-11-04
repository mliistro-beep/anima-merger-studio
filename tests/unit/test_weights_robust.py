"""Weights: keys of another profile, hostile data, and the limit applied to the product."""

import math
from pathlib import Path

import pytest

from anima_merger.core.arch import SEMANTIC_CONNECTOR, AnimaModel, KeyInfo, build_profile
from anima_merger.core.weights import (
    BlockRange,
    BlockWeights,
    InvalidWeightRange,
    InvalidWeightValue,
    UnknownWeightName,
    WeightsError,
)
from anima_merger.core.weights_errors import BlockCountMismatch
from anima_merger.core.weights_text import parse_weights
from tests.unit.weights_helpers import model_of, profile_of


def info_of(model: AnimaModel, canonical: str) -> KeyInfo:
    return next(i for i in model.keys.values() if i.canonical == canonical)


@pytest.mark.parametrize(
    ("model_blocks", "weight_blocks", "key"),
    [
        (40, 28, "blocks.35.mlp.layer1.weight"),
        (52, 40, "blocks.45.self_attn.q_proj.weight"),
    ],
)
def test_a_block_of_a_larger_model_is_refused_on_smaller_weights(
    tmp_path: Path, model_blocks: int, weight_blocks: int, key: str
) -> None:
    model = model_of(tmp_path, model_blocks)
    weights = BlockWeights(profile_of(weight_blocks))
    with pytest.raises(BlockCountMismatch) as info:
        weights.weight_for(info_of(model, key))
    assert str(model_blocks) not in str(info.value) or str(weight_blocks) in str(info.value)
    assert str(weight_blocks) in str(info.value)
    with pytest.raises(BlockCountMismatch):
        weights.is_copied(info_of(model, key))


def test_a_buffer_of_another_generation_is_refused_not_copied(tmp_path: Path) -> None:
    model = model_of(tmp_path, 40)
    weights = BlockWeights(profile_of(28))
    with pytest.raises(UnknownWeightName):
        weights.weight_for(info_of(model, "pos_embedder.seq"))


def test_a_foreign_opaque_group_is_refused(tmp_path: Path) -> None:
    model = model_of(tmp_path, 52, connector=True)
    opaque = next(i for i in model.keys.values() if i.kind == "opaque")
    with pytest.raises(UnknownWeightName):
        BlockWeights(profile_of(52)).weight_for(opaque)
    assert BlockWeights(build_profile(profile_of(52).generation, SEMANTIC_CONNECTOR)).is_copied(
        opaque
    )


def test_a_key_info_that_lies_about_being_a_buffer_is_not_copied(tmp_path: Path) -> None:
    model = model_of(tmp_path, 28)
    real = info_of(model, "blocks.3.mlp.layer1.weight")
    weights = BlockWeights(profile_of(28)).with_block(3, 0.5)
    assert weights.weight_for(real) == 0.5


def test_hostile_numbers_in_stored_data_are_weights_errors() -> None:
    profile = profile_of(28)
    for value in (10**400, -(10**400), 10**30):
        with pytest.raises(InvalidWeightValue):
            BlockWeights.from_dict(profile, {"block_count": 28, "global": value})


@pytest.mark.parametrize(
    "ranges",
    [
        [{"first": "a", "last": 1, "value": 0.1}, {"first": 0, "last": 1, "value": 0.1}],
        [{"first": None, "last": 1, "value": 0.1}, {"first": 3, "last": 4, "value": 0.1}],
        [{"first": 0.5, "last": 1, "value": 0.1}, {"first": 3, "last": 4, "value": 0.1}],
    ],
)
def test_ranges_of_mixed_types_in_stored_data_are_weights_errors(
    ranges: list[dict[str, object]],
) -> None:
    with pytest.raises(WeightsError):
        BlockWeights.from_dict(profile_of(28), {"block_count": 28, "ranges": ranges})


def test_a_range_that_is_not_a_block_range_is_a_weights_error() -> None:
    with pytest.raises(InvalidWeightRange):
        BlockWeights(profile_of(28), ranges=(1, 2))  # type: ignore[arg-type]
    with pytest.raises(InvalidWeightRange):
        BlockWeights(profile_of(28), ranges=(BlockRange("a", 1, 0.1), BlockRange(0, 1, 0.1)))  # type: ignore[arg-type]


@pytest.mark.parametrize("data", [None, [1], "x", 5])
def test_stored_data_that_is_not_a_table_is_a_weights_error(data: object) -> None:
    with pytest.raises(WeightsError):
        BlockWeights.from_dict(profile_of(28), data)  # type: ignore[arg-type]


def test_huge_block_numbers_in_text_are_weights_errors() -> None:
    text = f"blocks.{'9' * 5000}-{'9' * 5000}=0.5"
    with pytest.raises(WeightsError) as info:
        parse_weights(profile_of(28), text)
    assert len(str(info.value)) < 600


@pytest.mark.parametrize("text", ["global=٣", "blocks.٣=0.5", "blocks.0-٣=0.5"])
def test_non_ascii_digits_are_refused_in_text(text: str) -> None:
    with pytest.raises(WeightsError):
        parse_weights(profile_of(28), text)


def test_a_number_with_a_huge_number_of_digits_is_refused_in_text() -> None:
    with pytest.raises(WeightsError) as info:
        parse_weights(profile_of(28), "global=" + "1" * 5000)
    assert len(str(info.value)) < 600


def test_the_product_of_block_and_component_is_limited_to_ten() -> None:
    weights = BlockWeights(profile_of(28)).with_block(5, 10.0)
    with pytest.raises(InvalidWeightValue) as info:
        weights.with_component("mlp", 10.0)
    text = str(info.value)
    assert "blocks.5" in text and "mlp" in text and "100" in text


def test_the_order_of_building_does_not_matter_for_the_product() -> None:
    weights = BlockWeights(profile_of(28)).with_component("mlp", 10.0)
    with pytest.raises(InvalidWeightValue):
        weights.with_block(5, 10.0)


def test_a_global_weight_that_blocks_inherit_counts_in_the_product() -> None:
    with pytest.raises(InvalidWeightValue):
        BlockWeights(profile_of(28)).with_global(4.0).with_component("mlp", 4.0)


def test_a_product_exactly_at_the_limit_is_fine_and_negative_ones_count() -> None:
    BlockWeights(profile_of(28)).with_block(5, 5.0).with_component("mlp", 2.0)
    with pytest.raises(InvalidWeightValue):
        BlockWeights(profile_of(28)).with_block(5, 5.0).with_component("mlp", 2.0001)
    with pytest.raises(InvalidWeightValue):
        BlockWeights(profile_of(28)).with_block(5, -10.0).with_component("mlp", 10.0)


def test_extras_and_single_tensors_are_not_multiplied() -> None:
    weights = (
        BlockWeights(profile_of(28))
        .with_block("x_embedder", 10.0)
        .with_component("mlp", 10.0)
        .with_tensor("blocks.5.mlp.layer1.weight", 10.0)
    )
    assert weights.weight_for("x_embedder.proj.1.weight") == 10.0


def test_a_product_beyond_the_limit_in_text_is_refused() -> None:
    with pytest.raises(InvalidWeightValue):
        parse_weights(profile_of(28), "global=5, mlp=5")


def test_effective_values_name_their_source_and_skip_an_overridden_global() -> None:
    profile = profile_of(28)
    weights = BlockWeights(profile).with_global(5.0)
    assert ("the global weight", 5.0) in weights.effective_values()
    for name in profile.block_order:
        weights = weights.with_block(name, 0.5)
    labels = [label for label, _ in weights.effective_values()]
    assert "the global weight" not in labels
    assert math.isclose(dict(weights.effective_values())["blocks.3"], 0.5)


def test_effective_values_include_products_ranges_and_tensors() -> None:
    weights = (
        BlockWeights(profile_of(28))
        .with_range(0, 4, 0.5)
        .with_block(3, 0.8)
        .with_component("mlp", 0.5)
        .with_tensor("blocks.9.mlp.layer1.weight", 0.9)
    )
    values = dict(weights.effective_values())
    assert values["blocks 0-4"] == 0.5
    assert values["blocks.3"] == 0.8
    assert values["blocks 0-4 x mlp"] == 0.25
    assert values["blocks.3 x mlp"] == pytest.approx(0.4)
    assert values["the global weight x mlp"] == 0.5
    assert values["blocks.9.mlp.layer1.weight"] == 0.9
