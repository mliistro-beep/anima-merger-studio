"""M1.7 part C: block weights moved to a larger generation keep what every tensor gets."""

import dataclasses
from pathlib import Path

import pytest

from anima_merger.core.arch import CannotRemapDown, ManifestError, manifest_between
from anima_merger.core.remap_weights import remap_weights
from anima_merger.core.weights import BlockWeights
from anima_merger.core.weights_presets import PRESETS, preset_weights, random_weights
from tests.unit.remap_weights_helpers import origin_key, profile_of, resolved
from tests.unit.weights_helpers import model_of

STEPS = [(28, 40), (28, 52), (40, 52)]


def test_global_and_component_factors_are_copied() -> None:
    weights = BlockWeights(profile_of(28), global_weight=0.7).with_component("mlp", 0.5)
    moved = remap_weights(weights, profile_of(40))
    assert moved.profile is profile_of(40)
    assert moved.global_weight == 0.7
    assert moved.components == weights.components


def test_a_block_moves_with_its_number_and_its_copies_take_its_value() -> None:
    weights = BlockWeights(profile_of(28)).with_block(3, 0.3).with_block(2, 0.2)
    moved = remap_weights(weights, profile_of(40))
    # old 2 -> 3 and old 3 -> 4; block 2 is an insertion that copies old 1, block 5 one of old 3
    assert moved.group_weight("blocks.3") == 0.2
    assert moved.group_weight("blocks.4") == 0.3
    assert moved.group_weight("blocks.5") == 0.3
    assert moved.group_weight("blocks.2") == 1.0  # copy of old block 1, which had the global


def test_a_range_covers_the_copies_of_its_blocks_and_stops_there() -> None:
    weights = BlockWeights(profile_of(28), global_weight=0.9).with_range(0, 3, 0.5)
    moved = remap_weights(weights, profile_of(40))
    inside = {j for j in range(40) if moved.group_weight(f"blocks.{j}") == 0.5}
    assert inside == {0, 1, 2, 3, 4, 5}  # old 0-3 at 0,1,3,4 and the copies 2 and 5
    assert moved.group_weight("blocks.6") == 0.9


def test_a_block_set_apart_inside_a_range_splits_the_range_in_pieces() -> None:
    # Old block 3 has its own value; its new place (4) and its copy (5) sit in the middle of
    # what was one range, so the range becomes two and the two blocks keep the single value.
    weights = BlockWeights(profile_of(28), global_weight=0.0).with_range(0, 5, 0.4)
    weights = weights.with_block(3, 0.9)
    moved = remap_weights(weights, profile_of(40))
    assert [(r.first, r.last) for r in moved.ranges] == [(0, 3), (6, 8)]
    assert moved.group_weight("blocks.4") == moved.group_weight("blocks.5") == 0.9
    assert moved.group_weight("blocks.9") == 0.0
    assert resolved_equal(weights, moved, 28, 40)


def resolved_equal(old: BlockWeights, new: BlockWeights, a: int, b: int) -> bool:
    before, after = resolved(old), resolved(new)
    return all(value == before.get(origin_key(key, a, b)) for key, value in after.items())


def test_extra_groups_are_unchanged() -> None:
    weights = (
        BlockWeights(profile_of(28), global_weight=0.5)
        .with_block("x_embedder", 0.1)
        .with_block("llm_adapter", 0.2)
        .with_block("final_layer", 0.3)
    )
    moved = remap_weights(weights, profile_of(52))
    assert moved.group_weight("x_embedder") == 0.1
    assert moved.group_weight("llm_adapter") == 0.2
    assert moved.group_weight("final_layer") == 0.3
    assert moved.group_weight("t_embedder") == 0.5


def test_a_tensor_override_follows_its_block_and_its_copies() -> None:
    weights = (
        BlockWeights(profile_of(28), global_weight=0.5)
        .with_tensor("blocks.3.mlp.layer1.weight", 0.9)
        .with_tensor("llm_adapter.blocks.0.self_attn.q_proj.weight", 0.8)
        .with_tensor("final_layer.linear.weight", 0.7)
    )
    moved = remap_weights(weights, profile_of(40))
    assert dict(moved.tensors) == {
        "blocks.4.mlp.layer1.weight": 0.9,
        "blocks.5.mlp.layer1.weight": 0.9,
        "llm_adapter.blocks.0.self_attn.q_proj.weight": 0.8,
        "final_layer.linear.weight": 0.7,
    }
    assert moved.weight_for("blocks.3.mlp.layer1.weight") == 0.5


def test_the_copied_tensors_stay_copied() -> None:
    moved = remap_weights(BlockWeights(profile_of(28)), profile_of(40))
    assert moved.is_copied("pos_embedder.seq")
    assert moved.weight_for("pos_embedder.seq") is None


def test_the_input_is_not_changed() -> None:
    weights = BlockWeights(profile_of(28)).with_range(0, 5, 0.5).with_block(2, 0.1)
    before = weights.to_dict()
    remap_weights(weights, profile_of(52))
    assert weights.to_dict() == before


def sample_weights(blocks: int) -> list[BlockWeights]:
    profile = profile_of(blocks)
    base = BlockWeights(profile, global_weight=0.8)
    mixed = (
        base.with_range(0, 4, 0.2)
        .with_range(10, 14, 1.3)
        .with_block(2, 0.9)
        .with_block(12, 0.1)
        .with_block("llm_adapter", 0.4)
        .with_component("cross_attn", 0.5)
        .with_tensor("blocks.1.mlp.layer2.weight", 0.25)
        .with_tensor("blocks.12.self_attn.q_proj.weight", 0.75)
        .with_tensor("t_embedder.1.linear_1.weight", 0.6)
    )
    presets = [preset_weights(profile, name) for name in PRESETS]
    randoms = [random_weights(profile, seed, low=-0.5, high=1.5) for seed in range(5)]
    return [base, mixed, *presets, *randoms]


@pytest.mark.parametrize(("old", "new"), STEPS)
def test_every_tensor_gets_the_weight_of_the_tensor_it_comes_from(old: int, new: int) -> None:
    for weights in sample_weights(old):
        moved = remap_weights(weights, profile_of(new))
        before, after = resolved(weights), resolved(moved)
        assert set(after) == set(profile_of(new).tensors)
        for key, value in after.items():
            # Exactly equal; the tensors the smaller generation lacks (pos_embedder) are copied.
            assert value == before.get(origin_key(key, old, new))


@pytest.mark.parametrize(("old", "new"), STEPS)
def test_the_old_blocks_keep_their_resolved_weights_exactly(old: int, new: int) -> None:
    manifest = manifest_between(old, new)
    for weights in sample_weights(old):
        moved = remap_weights(weights, profile_of(new))
        for block in range(old):
            for key in profile_of(old).tensors:
                if key.startswith(f"blocks.{block}."):
                    moved_key = f"blocks.{manifest.new_position(block)}." + key.split(".", 2)[2]
                    assert moved.weight_for(moved_key) == weights.weight_for(key)


def test_28_to_40_to_52_equals_28_to_52_for_every_key() -> None:
    for weights in sample_weights(28):
        chained = remap_weights(remap_weights(weights, profile_of(40)), profile_of(52))
        direct = remap_weights(weights, profile_of(52))
        assert resolved(chained) == resolved(direct)
        assert chained.global_weight == direct.global_weight
        assert chained.components == direct.components


@pytest.mark.parametrize("blocks", [28, 40, 52])
def test_the_same_block_count_changes_nothing(blocks: int) -> None:
    for weights in sample_weights(blocks):
        assert remap_weights(weights, profile_of(blocks)) == weights


def test_the_variant_of_the_target_is_accepted(tmp_path: Path) -> None:
    variant = model_of(tmp_path, 52, connector=True).profile
    moved = remap_weights(BlockWeights(profile_of(40)).with_range(0, 3, 0.5), variant)
    assert moved.profile is variant
    assert moved.is_copied("anima_v2_connector.semantic_resampler.latents")


@pytest.mark.parametrize(("old", "new"), [(40, 28), (52, 28), (52, 40)])
def test_going_down_is_cannot_remap_down(old: int, new: int) -> None:
    with pytest.raises(CannotRemapDown):
        remap_weights(BlockWeights(profile_of(old)), profile_of(new))


def test_the_result_is_immutable() -> None:
    moved = remap_weights(BlockWeights(profile_of(28)), profile_of(40))
    with pytest.raises(dataclasses.FrozenInstanceError):
        moved.global_weight = 2.0  # type: ignore[misc]
    assert issubclass(CannotRemapDown, ManifestError)
