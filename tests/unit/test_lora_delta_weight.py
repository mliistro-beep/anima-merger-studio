"""effective_weight: the strength of a LoRA times the block weight of the tensor it changes."""

import math

import pytest

from anima_merger.core.arch import LoraTarget
from anima_merger.core.lora_delta import effective_weight
from anima_merger.core.lora_delta_errors import InvalidDeltaValue, LoraTargetMismatch
from anima_merger.core.weights import BlockWeights
from tests.unit.lora_delta_helpers import CopyingWeights
from tests.unit.weights_helpers import profile_of

PROFILE = profile_of(28)


def target(module: str) -> LoraTarget:
    return PROFILE.lora_targets[module]


def test_default_weights_give_the_strength() -> None:
    weights = BlockWeights(PROFILE)
    assert effective_weight(0.8, weights, target("blocks.3.mlp.layer1")) == pytest.approx(0.8)


def test_a_negative_strength_is_kept() -> None:
    weights = BlockWeights(PROFILE).with_global(0.5)
    assert effective_weight(-2.0, weights, target("blocks.3.mlp.layer1")) == pytest.approx(-1.0)


def test_global_range_and_block_weights_reach_the_right_blocks() -> None:
    weights = BlockWeights(PROFILE).with_global(0.5).with_range(0, 9, 0.25).with_block(4, 0.75)
    mlp = "mlp.layer1"
    assert effective_weight(2.0, weights, target(f"blocks.15.{mlp}")) == pytest.approx(1.0)
    assert effective_weight(2.0, weights, target(f"blocks.2.{mlp}")) == pytest.approx(0.5)
    assert effective_weight(2.0, weights, target(f"blocks.4.{mlp}")) == pytest.approx(1.5)


def test_the_component_factor_only_reaches_its_component() -> None:
    weights = BlockWeights(PROFILE).with_component("cross_attn", 0.5)
    assert effective_weight(1.0, weights, target("blocks.1.cross_attn.q_proj")) == 0.5
    assert effective_weight(1.0, weights, target("blocks.1.self_attn.q_proj")) == 1.0


def test_adaln_targets_follow_the_adaln_component_factor() -> None:
    weights = BlockWeights(PROFILE).with_component("adaln", 0.0).with_block(2, 2.0)
    ada = target("blocks.2.adaln_modulation_mlp.1")
    assert ada.component == "adaln"
    assert effective_weight(1.0, weights, ada) == 0.0
    weights = BlockWeights(PROFILE).with_block(2, 2.0)
    assert effective_weight(0.5, weights, ada) == pytest.approx(1.0)


def test_a_tensor_override_wins_over_block_and_component() -> None:
    mod = target("blocks.1.mlp.layer2")
    weights = (
        BlockWeights(PROFILE)
        .with_block(1, 0.3)
        .with_component("mlp", 0.5)
        .with_tensor(mod.weight_key, 0.9)
    )
    assert effective_weight(1.0, weights, mod) == pytest.approx(0.9)


def test_llm_adapter_targets_follow_their_group_weight() -> None:
    adapter = target("llm_adapter.blocks.0.cross_attn.q_proj")
    assert adapter.block is None
    weights = BlockWeights(PROFILE).with_global(0.5).with_block("llm_adapter", 0.25)
    assert effective_weight(2.0, weights, adapter) == pytest.approx(0.5)
    assert effective_weight(2.0, BlockWeights(PROFILE).with_global(0.5), adapter) == 1.0


def test_none_is_returned_when_the_weights_copy_the_tensor() -> None:
    weights = CopyingWeights(PROFILE)
    assert effective_weight(1.0, weights, target("blocks.0.mlp.layer1")) is None
    assert effective_weight(1.0, weights, target("llm_adapter.blocks.0.cross_attn.q_proj")) is None


def test_no_linear_of_the_profile_is_copied_by_plain_weights() -> None:
    weights = BlockWeights(PROFILE)
    assert all(effective_weight(1.0, weights, t) is not None for t in PROFILE.lora_targets.values())


@pytest.mark.parametrize("strength", [math.nan, math.inf, -math.inf])
def test_a_strength_that_is_not_finite_is_refused(strength: float) -> None:
    with pytest.raises(InvalidDeltaValue, match="strength"):
        effective_weight(strength, BlockWeights(PROFILE), target("blocks.0.mlp.layer1"))


def test_a_text_encoder_target_has_no_block_weight() -> None:
    from anima_merger.core.arch import build_text_encoder_profile

    te = next(iter(build_text_encoder_profile().lora_targets.values()))
    with pytest.raises(LoraTargetMismatch, match="text encoder"):
        effective_weight(1.0, BlockWeights(PROFILE), te)


def test_a_product_that_overflows_is_refused() -> None:
    weights = BlockWeights(PROFILE).with_global(2.0)
    with pytest.raises(InvalidDeltaValue, match="not a finite number"):
        effective_weight(1e308, weights, target("blocks.0.mlp.layer1"))
