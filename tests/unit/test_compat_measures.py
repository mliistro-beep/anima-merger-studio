"""Cosine, overlap and total strength of a pair, against dense full-matrix computations."""

import math
from pathlib import Path

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.compat_types import Light
from anima_merger.core.weights import BlockWeights
from tests.synthetic import LoraModule
from tests.unit.compat_helpers import (
    dense_for,
    factors_lora,
    in_block,
    in_component,
    negated,
    only_pair,
    oracle,
    pattern_fn,
    random_fn,
    run,
    run_paths,
)
from tests.unit.lora_merge_helpers import entry

PROFILE_28 = build_profile(GENERATIONS[28])


def test_the_same_update_has_cosine_one_and_is_red(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(1))
    pair = only_pair(run_paths(a, b))
    assert pair.total.cosine == pytest.approx(1.0, abs=1e-6)
    assert pair.total.overlap == pytest.approx(1.0, abs=1e-5)
    assert pair.light is Light.RED


def test_a_negative_strength_flips_the_sign_and_is_red(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(1))
    pair = only_pair(run_paths(a, b, strengths=[1.0, -1.0]))
    assert pair.total.cosine == pytest.approx(-1.0, abs=1e-6)
    assert pair.total.strength_ratio == pytest.approx(0.0, abs=1e-6)
    assert pair.light is Light.RED


def test_a_negated_up_matrix_gives_cosine_minus_one(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(2))
    b = factors_lora(tmp_path, "b.safetensors", negated(random_fn(2)))
    pair = only_pair(run_paths(a, b))
    assert pair.total.cosine == pytest.approx(-1.0, abs=1e-6)
    assert pair.light is Light.RED


def test_orthogonal_updates_have_cosine_zero_and_are_green(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", pattern_fn([0, 1], [0, 1]))
    b = factors_lora(tmp_path, "b.safetensors", pattern_fn([2, 3], [2, 3]))
    pair = only_pair(run_paths(a, b))
    assert pair.total.cosine == pytest.approx(0.0, abs=1e-9)
    assert pair.total.overlap == pytest.approx(0.0, abs=1e-9)
    assert pair.light is Light.GREEN


def test_the_same_subspace_in_different_directions_overlaps_fully_with_cosine_zero(
    tmp_path: Path,
) -> None:
    a = factors_lora(tmp_path, "a.safetensors", pattern_fn([0, 1], [0, 1]))
    b = factors_lora(tmp_path, "b.safetensors", pattern_fn([0, 1], [2, 3]))
    pair = only_pair(run_paths(a, b))
    assert pair.total.cosine == pytest.approx(0.0, abs=1e-9)
    assert pair.total.overlap == pytest.approx(1.0, abs=1e-5)
    assert pair.light is Light.RED  # the overlap lights it


def test_the_total_strength_of_identical_loras_is_two_and_of_orthogonal_ones_root_two(
    tmp_path: Path,
) -> None:
    a = factors_lora(tmp_path, "a.safetensors", pattern_fn([0, 1], [0, 1]))
    same = factors_lora(tmp_path, "same.safetensors", pattern_fn([0, 1], [0, 1]))
    other = factors_lora(tmp_path, "other.safetensors", pattern_fn([2, 3], [2, 3]))
    assert only_pair(run_paths(a, same)).total.strength_ratio == pytest.approx(2.0, abs=1e-6)
    assert only_pair(run_paths(a, other)).total.strength_ratio == pytest.approx(
        math.sqrt(2), abs=1e-6
    )


def test_the_cosine_from_small_matrices_equals_the_full_matrix_cosine(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(3, rank=3), alpha=2.0)
    b = factors_lora(tmp_path, "b.safetensors", random_fn(4, rank=5), alpha=7.0)
    pair = only_pair(run_paths(a, b, strengths=[0.8, 1.3]))
    want = oracle(dense_for(a, 0.8), dense_for(b, 1.3))
    assert pair.total.cosine == pytest.approx(want.cosine, abs=1e-6)
    assert pair.total.strength_ratio == pytest.approx(want.ratio, abs=1e-6)
    assert pair.total.overlap == pytest.approx(want.overlap, abs=1e-5)
    assert pair.total.chance == pytest.approx(want.chance, abs=1e-6)
    assert pair.total.modules == 280


def test_blocks_and_components_equal_the_dense_values(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(5, rank=3))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(6, rank=4))
    pair = only_pair(run_paths(a, b, strengths=[1.0, 0.6]))
    da, db = dense_for(a, 1.0), dense_for(b, 0.6)
    for row in pair.blocks:
        want = oracle(da, db, in_block(row.block))
        assert row.measures.cosine == pytest.approx(want.cosine, abs=1e-6)
        assert row.measures.overlap == pytest.approx(want.overlap, abs=1e-5)
        assert row.measures.strength_ratio == pytest.approx(want.ratio, abs=1e-6)
    assert [row.block for row in pair.blocks] == list(range(28))
    by_component = {row.component: row.measures for row in pair.components}
    assert set(by_component) == {"self_attn", "cross_attn", "mlp", "adaln"}
    for name in ("self_attn", "cross_attn", "mlp"):
        want = oracle(da, db, in_component(name))
        assert by_component[name].cosine == pytest.approx(want.cosine, abs=1e-6)
        assert by_component[name].modules == 28 * (4 if name != "mlp" else 2)
    assert by_component["adaln"].cosine is None  # no adaLN module in either LoRA


def test_block_weights_of_zero_remove_a_block(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(7))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(8))
    weights = BlockWeights(PROFILE_28).with_block(5, 0.0)
    report = run([entry(a), entry(b, 1.0, weights)])
    pair = only_pair(report)
    block = pair.blocks[5]
    assert block.share_b == 0.0
    assert block.significant is False
    assert block.measures.modules == 0
    assert block.measures.cosine is None
    assert pair.modules_only_a == 10
    assert pair.modules_only_b == 0
    want = oracle(dense_for(a, 1.0), dense_for(b, 1.0), lambda p: not in_block(5)(p))
    assert pair.total.cosine == pytest.approx(want.cosine, abs=1e-6)


def test_block_weights_scale_the_update_of_a_block(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(7))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(8))
    weights = BlockWeights(PROFILE_28).with_block(3, 0.5)
    pair = only_pair(run([entry(a), entry(b, 2.0, weights)]))
    db = {k: (v * (1.0 if not in_block(3)(k) else 0.5) * 2.0) for k, v in dense_for(b, 1.0).items()}
    want = oracle(dense_for(a, 1.0), db)
    assert pair.total.cosine == pytest.approx(want.cosine, abs=1e-6)
    assert pair.total.strength_ratio == pytest.approx(want.ratio, abs=1e-6)


def adaln_first_layers(module: LoraModule) -> bool:
    return module.adaln and module.path.endswith(".1")


def test_a_small_output_dimension_does_not_light_the_overlap_by_chance(tmp_path: Path) -> None:
    # Two planes in a 3-dimensional output always share a line: the raw overlap is 0.5 although
    # the updates have nothing to do with each other (cosine 0, chance 2/3).
    a = factors_lora(
        tmp_path,
        "a.safetensors",
        pattern_fn([0, 1], [0, 1]),
        modules="with_adaln",
        only=adaln_first_layers,
    )
    b = factors_lora(
        tmp_path,
        "b.safetensors",
        pattern_fn([1, 2], [2, 3]),
        modules="with_adaln",
        only=adaln_first_layers,
    )
    pair = only_pair(run_paths(a, b))
    assert [r for r in pair.reasons if r.measure == "overlap"] == []
    assert pair.light is Light.GREEN
    total = pair.total
    assert total.cosine == pytest.approx(0.0, abs=1e-9)
    assert total.overlap == pytest.approx(0.5, abs=1e-6)
    assert total.chance == pytest.approx(2 / 3, abs=1e-6)
    assert total.overlap_adjusted == pytest.approx(0.0, abs=1e-6)
