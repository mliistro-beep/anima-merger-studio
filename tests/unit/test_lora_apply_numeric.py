"""The numbers of a bake: what the tensors of the output hold."""

import math
import re
import struct
from pathlib import Path

import pytest
import torch

from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.precision import Precision
from anima_merger.core.weights import BlockWeights
from tests.unit.bake_helpers import (
    OracleLora,
    bake,
    default_weights,
    entry,
    expected_updates,
    make_checkpoint,
    make_lora,
)
from tests.unit.conversion_helpers import reference_tensors, stored


def _assert_matches(out: Path, expected: dict[str, torch.Tensor]) -> None:
    got = reference_tensors(out)
    assert set(got) == set(expected)
    for key, value in got.items():
        torch.testing.assert_close(value.double(), expected[key], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
@pytest.mark.parametrize("modules", ["standard", "with_adaln"])
def test_fp32_output_is_the_checkpoint_plus_the_update(
    tmp_path: Path, fmt: str, modules: str
) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = make_lora(tmp_path, fmt=fmt, modules=modules, alpha=2.0 if fmt == "kohya" else None)
    result, out = bake(tmp_path, ckpt, [entry(ckpt, lora, 0.75)], precision=Precision.FP32)
    _assert_matches(out, expected_updates(ckpt, [OracleLora(lora, 28, fmt, modules, 0.75)]))
    assert result.stats.changed == 28 * (16 if modules == "with_adaln" else 10)


def test_negative_strength_subtracts_the_update(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = make_lora(tmp_path)
    _, out = bake(tmp_path, ckpt, [entry(ckpt, lora, -1.25)], precision=Precision.FP32)
    _assert_matches(out, expected_updates(ckpt, [OracleLora(lora, 28, strength=-1.25)]))


def test_block_and_component_weights_scale_the_update(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = make_lora(tmp_path, modules="with_adaln")
    weights = (
        default_weights(ckpt)
        .with_block(2, 0.5)
        .with_block(5, 0.0)
        .with_component("mlp", 0.25)
        .with_component("adaln", 2.0)
    )
    result, out = bake(tmp_path, ckpt, [entry(ckpt, lora, -0.5, weights)], precision=Precision.FP32)
    oracle = OracleLora(
        lora, 28, modules="with_adaln", strength=-0.5,
        block_weights={2: 0.5, 5: 0.0}, components={"mlp": 0.25, "adaln": 2.0},
    )  # fmt: skip
    _assert_matches(out, expected_updates(ckpt, [oracle]))
    assert result.stats.skipped_weight_zero == 16  # block 5: every module of the block


def test_strength_zero_gives_the_checkpoint_byte_for_byte(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="BF16")
    a, b = make_lora(tmp_path, "a.safetensors"), make_lora(tmp_path, "b.safetensors", seed=3)
    result, out = bake(tmp_path, ckpt, [entry(ckpt, a, 0.0), entry(ckpt, b, 0.0)])
    before, after = stored(ckpt), stored(out)
    assert list(after) == list(before)
    assert all(after[key][0] == before[key][0] for key in before)  # same dtype
    assert after == before
    assert result.stats.changed == 0
    assert result.stats.skipped_weight_zero == 2 * 28 * 10
    assert result.rounding.measured == 0
    assert result.rounding.worst_name is None


def test_two_loras_in_one_bake_equal_two_bakes_in_a_row(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    a = make_lora(tmp_path, "a.safetensors", alpha=3.0)
    b = make_lora(tmp_path, "b.safetensors", fmt="peft", seed=3)
    both, out = bake(
        tmp_path, ckpt, [entry(ckpt, a, 0.6), entry(ckpt, b, -0.4)], precision=Precision.FP32
    )
    first_result, first = bake(
        tmp_path, ckpt, [entry(ckpt, a, 0.6)], name="first.safetensors", precision=Precision.FP32
    )
    second_result, second = bake(
        tmp_path, first, [entry(first, b, -0.4)], name="second.safetensors",
        precision=Precision.FP32,
    )  # fmt: skip
    ours, theirs = reference_tensors(out), reference_tensors(second)
    for key, value in ours.items():
        torch.testing.assert_close(value, theirs[key], rtol=1e-5, atol=1e-6)
    oracle = [OracleLora(a, 28, strength=0.6), OracleLora(b, 28, "peft", strength=-0.4)]
    _assert_matches(out, expected_updates(ckpt, oracle))
    assert both.stats.changed == first_result.stats.changed == second_result.stats.changed


def test_minus_one_then_plus_one_gives_back_the_original(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = make_lora(tmp_path)
    _, down = bake(
        tmp_path, ckpt, [entry(ckpt, lora, -1.0)], name="down.safetensors", precision=Precision.FP32
    )
    _, back = bake(
        tmp_path, down, [entry(down, lora, 1.0)], name="back.safetensors", precision=Precision.FP32
    )
    original, restored = reference_tensors(ckpt), reference_tensors(back)
    changed = 0
    for key, value in original.items():
        torch.testing.assert_close(restored[key], value, rtol=0, atol=1e-6)
        changed += int(not torch.equal(reference_tensors(down)[key], value))
    assert changed == 28 * 10


def _touched(key: str) -> bool:
    """The 280 linears of the 28 blocks that the tiny LoRAs change."""
    return bool(re.search(r"\.blocks\.\d+\.(self_attn|cross_attn|mlp)\.\w+\.weight$", key)) and (
        "llm_adapter" not in key and "norm" not in key
    )


def test_untouched_tensors_are_copied_byte_for_byte(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="BF16")
    lora = make_lora(tmp_path)
    result, out = bake(tmp_path, ckpt, [entry(ckpt, lora, 1.0)])
    before, after = stored(ckpt), stored(out)
    touched = [key for key in before if _touched(key)]
    assert len(touched) == 280
    assert all(before[key] == after[key] for key in before if key not in touched)
    assert all(before[key] != after[key] for key in touched)
    assert result.stats.changed == 280
    assert result.stats.copied == len(before) - 280
    assert result.stats.reencoded == 0
    assert {dtype for dtype, _, _ in after.values()} == {"BF16"}


def test_a_precision_reencodes_every_float_tensor(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32")
    lora = make_lora(tmp_path)
    result, out = bake(tmp_path, ckpt, [entry(ckpt, lora, 1.0)], precision=Precision.BF16)
    after = stored(out)
    assert {dtype for dtype, _, _ in after.values()} == {"BF16"}
    assert result.stats.reencoded == len(after)
    assert result.stats.changed == 280


def test_the_weights_must_be_for_the_checkpoint(tmp_path: Path) -> None:
    from anima_merger.core.weights_errors import BlockCountMismatch

    ckpt = make_checkpoint(tmp_path)
    other = make_checkpoint(tmp_path, "other.safetensors", blocks=40)
    lora = make_lora(tmp_path)
    wrong = BlockWeights(detect_anima(read_header(other)).profile)
    with pytest.raises(BlockCountMismatch):
        bake(tmp_path, ckpt, [entry(ckpt, lora, 1.0, wrong)])


def _lora_with_block_replaced(source: Path, dest: Path, block: int, fill: float | None) -> Path:
    """A copy of a float32 LoRA in which every factor of `block` is NaN (or cut to one value)."""
    from tests.st_files import write_safetensors

    marker = f"lora_unet_blocks_{block}_"
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    for key, (dtype, shape, raw) in stored(source).items():
        tensors[key] = (dtype, shape)
        broken = marker in key and not key.endswith(".alpha")
        data[key] = (
            struct.pack(f"<{len(raw) // 4}f", *([math.nan] * (len(raw) // 4))) if broken else raw
        )
    return write_safetensors(dest, tensors, data=data)


def test_a_weight_zero_block_never_reads_its_factors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.io_tensor_data import TensorReader

    ckpt = make_checkpoint(tmp_path)
    lora = make_lora(tmp_path)
    weights = default_weights(ckpt).with_block(5, 0.0)
    read: list[str] = []
    original = TensorReader.read

    def spy(self: TensorReader, key: str, **kwargs: bool) -> torch.Tensor:
        read.append(key)
        return original(self, key, **kwargs)

    monkeypatch.setattr(TensorReader, "read", spy)
    bake(tmp_path, ckpt, [entry(ckpt, lora, 1.0, weights)], precision=Precision.FP32)
    assert any("lora_unet_blocks_4_" in key for key in read)  # the other blocks were read
    assert not [key for key in read if "lora_unet_blocks_5_" in key]


def test_a_damaged_factor_under_a_weight_zero_block_does_not_raise(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    good = make_lora(tmp_path)
    damaged = _lora_with_block_replaced(good, tmp_path / "damaged.safetensors", 5, None)
    weights = default_weights(ckpt).with_block(5, 0.0)
    _, out = bake(tmp_path, ckpt, [entry(ckpt, damaged, 1.0, weights)], precision=Precision.FP32)
    expected = expected_updates(ckpt, [OracleLora(good, 28, block_weights={5: 0.0})])
    _assert_matches(out, expected)
    from anima_merger.core.io_tensor_data import TensorReadError

    with pytest.raises(TensorReadError):  # the same damage under a used block is still caught
        bake(tmp_path, ckpt, [entry(ckpt, damaged)], name="again.safetensors")
