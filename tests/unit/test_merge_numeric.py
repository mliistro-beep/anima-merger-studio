"""The numeric properties of a checkpoint merge, checked with an oracle written for the test."""

from pathlib import Path

import pytest
import torch

from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.methods import model_stock, slerp
from tests.unit.conversion_helpers import reference_tensors, stored
from tests.unit.merge_helpers import (
    block_of,
    ckpt,
    expect_blend,
    merge,
    same_bytes,
    weights_for,
)

NEEDS = [
    ("weighted_sum", 2),
    ("slerp", 2),
    ("cosine_a", 2),
    ("cosine_b", 2),
    ("add_difference", 3),
    ("model_stock", 3),
]


@pytest.fixture
def trio(tmp_path: Path) -> list[Path]:
    return [ckpt(tmp_path, f"{n}.safetensors", seed=i + 1) for i, n in enumerate("abc")]


@pytest.mark.parametrize(("method", "count"), NEEDS)
def test_weight_zero_gives_the_bytes_of_a_for_every_tensor(
    tmp_path: Path, trio: list[Path], method: str, count: int
) -> None:
    _, out = merge(tmp_path, trio[:count], method=method, glob=0.0)
    assert list(stored(out).items()) == list(stored(trio[0]).items())


def test_weight_one_with_weighted_sum_gives_the_bytes_of_b(
    tmp_path: Path, trio: list[Path]
) -> None:
    _, out = merge(tmp_path, trio[:2], glob=1.0)
    assert list(stored(out).items()) == list(stored(trio[1]).items())


def test_a_half_mix_is_the_average_of_the_two(tmp_path: Path, trio: list[Path]) -> None:
    _, out = merge(tmp_path, trio[:2], glob=0.5)
    expect_blend(tmp_path, out, trio[0], trio[1], 0.5, lambda key: True)


def test_block_weights_only_touch_their_blocks(tmp_path: Path, trio: list[Path]) -> None:
    weights = weights_for(trio[0], 0.0).with_block(5, 1.0).with_range(10, 12, 1.0)
    _, out = merge(tmp_path, trio[:2], weights=weights)
    touched = {5, 10, 11, 12}
    for key in stored(out):
        source = trio[1] if block_of(key) in touched else trio[0]
        assert same_bytes(out, source, key), key


def test_the_extra_groups_follow_their_own_weight(tmp_path: Path, trio: list[Path]) -> None:
    weights = weights_for(trio[0], 0.0).with_block("llm_adapter", 1.0)
    _, out = merge(tmp_path, trio[:2], weights=weights)
    for key in stored(out):
        source = (
            trio[1] if ".llm_adapter." in key or key.startswith("net.llm_adapter.") else trio[0]
        )
        assert same_bytes(out, source, key), key


def test_a_component_factor_only_touches_that_component(tmp_path: Path, trio: list[Path]) -> None:
    weights = weights_for(trio[0], 1.0).with_component("mlp", 0.0)
    _, out = merge(tmp_path, trio[:2], weights=weights)
    for key in stored(out):
        is_block_mlp = block_of(key) is not None and ".mlp." in key
        source = trio[0] if is_block_mlp else trio[1]
        assert same_bytes(out, source, key), key


def test_a_tensor_override_touches_one_tensor(tmp_path: Path, trio: list[Path]) -> None:
    target = "blocks.3.mlp.layer1.weight"
    weights = weights_for(trio[0], 0.0).with_tensor(target, 1.0)
    _, out = merge(tmp_path, trio[:2], weights=weights)
    for key in stored(out):
        source = trio[1] if key == f"net.{target}" else trio[0]
        assert same_bytes(out, source, key), key


def test_add_difference_with_b_equal_to_c_gives_a(tmp_path: Path, trio: list[Path]) -> None:
    twin = ckpt(tmp_path, "twin.safetensors", seed=2)
    _, out = merge(tmp_path, [trio[0], trio[1], twin], method="add_difference", glob=1.0)
    assert list(stored(out).items()) == list(stored(trio[0]).items())


def test_add_difference_adds_what_b_has_over_c(tmp_path: Path, trio: list[Path]) -> None:
    base = ckpt(tmp_path, "zero.safetensors", values="zeros")
    _, out = merge(tmp_path, [trio[0], trio[1], base], method="add_difference", glob=0.5)
    got, a, b = (reference_tensors(p) for p in (out, trio[0], trio[1]))
    for key, value in got.items():
        torch.testing.assert_close(
            value.double(), a[key].double() + 0.5 * b[key].double(), rtol=1e-2, atol=1e-3
        )


def test_model_stock_of_two_equal_others_gives_them_at_full_weight(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", seed=1, dtype="F32")
    b = ckpt(tmp_path, "b.safetensors", seed=2, dtype="F32")
    c = ckpt(tmp_path, "c.safetensors", seed=2, dtype="F32")
    _, out = merge(tmp_path, [a, b, c], method="model_stock", glob=1.0)
    got, want = reference_tensors(out), reference_tensors(b)
    for key, value in got.items():
        torch.testing.assert_close(value, want[key], rtol=0, atol=1e-6)


def test_model_stock_of_three_different_models_matches_the_method(tmp_path: Path) -> None:
    paths = [
        ckpt(tmp_path, f"{n}.safetensors", seed=i + 3, dtype="F32") for i, n in enumerate("abc")
    ]
    _, out = merge(tmp_path, paths, method="model_stock", glob=0.7)
    got, a, b, c = (reference_tensors(p) for p in (out, *paths))
    key = "net.blocks.4.self_attn.q_proj.weight"
    expected = model_stock(a[key], [b[key], c[key]], 0.7)
    torch.testing.assert_close(got[key], expected, rtol=1e-6, atol=1e-6)
    assert not torch.equal(got[key], a[key])


def test_slerp_matches_the_method_per_tensor(tmp_path: Path, trio: list[Path]) -> None:
    paths = [
        ckpt(tmp_path, f"{n}.safetensors", seed=i + 5, dtype="F32") for i, n in enumerate("ab")
    ]
    _, out = merge(tmp_path, paths, method="slerp", glob=0.3)
    got, a, b = (reference_tensors(p) for p in (out, *paths))
    key = "net.blocks.2.mlp.layer2.weight"
    torch.testing.assert_close(got[key], slerp(a[key], b[key], 0.3), rtol=1e-6, atol=1e-6)


def test_a_weight_outside_zero_to_one_extrapolates_and_warns(
    tmp_path: Path, trio: list[Path]
) -> None:
    result, out = merge(tmp_path, trio[:2], glob=1.5)
    assert out.exists()
    assert any("outside the usual range" in w for w in result.warnings)
    expect_blend(tmp_path, out, trio[0], trio[1], 1.5, lambda key: True)


def test_the_model_is_read_back_as_the_same_generation(tmp_path: Path, trio: list[Path]) -> None:
    _, out = merge(tmp_path, trio[:2])
    assert detect_anima(read_header(out)).block_count == 28
