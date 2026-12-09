"""The part of the update lost by rounding to the precision of the output."""

import math
from pathlib import Path

import pytest
import torch

from anima_merger.core.lora_apply_rounding import (
    LOSS_WARNING_THRESHOLD,
    RoundingStats,
    RoundingTally,
    decode_stored,
    rounding_findings,
    rounding_loss,
)
from anima_merger.core.precision import Precision, encode_tensor
from tests.unit.bake_helpers import bake, default_weights, entry, make_checkpoint, make_lora

STEP = 2.0**-7  # the spacing of bf16 values between 1 and 2


def test_an_update_below_the_resolution_is_entirely_lost() -> None:
    original = torch.ones(4)
    update = torch.full((4,), STEP / 4)  # 1 + STEP / 4 rounds back to 1
    decoded = (original + update).to(torch.bfloat16).to(torch.float32)
    assert rounding_loss(original, update, decoded) == pytest.approx(1.0)


def test_an_update_the_precision_can_hold_is_not_lost() -> None:
    original = torch.ones(4)
    update = torch.full((4,), STEP)
    decoded = (original + update).to(torch.bfloat16).to(torch.float32)
    assert rounding_loss(original, update, decoded) == 0.0


def test_a_half_lost_update_is_measured_exactly() -> None:
    original = torch.ones(2)
    update = torch.tensor([STEP, STEP / 4])
    decoded = (original + update).to(torch.bfloat16).to(torch.float32)
    expected = (STEP / 4) / math.hypot(STEP, STEP / 4)
    assert rounding_loss(original, update, decoded) == pytest.approx(expected, rel=1e-5)


def test_a_zero_update_has_no_loss_to_measure() -> None:
    zeros = torch.zeros(3)
    assert rounding_loss(torch.ones(3), zeros, torch.ones(3)) is None


def test_the_decoded_bytes_are_the_ones_the_file_will_hold() -> None:
    values = torch.tensor([[1.0, 1.0 + STEP / 4], [-3.0, 0.0]])
    for precision in (Precision.FP32, Precision.BF16, Precision.FP16):
        encoded = encode_tensor(values, precision, path=Path("x"), name="t")
        decoded = decode_stored(encoded.data, precision, values.shape)
        assert decoded.dtype == torch.float32
        assert torch.equal(decoded, values.to(precision.torch_dtype).to(torch.float32))


def test_fp8_bytes_are_decoded_too() -> None:
    values = torch.tensor([1.0, 1.1, -2.0, 0.0])
    encoded = encode_tensor(values, Precision.FP8, path=Path("x"), name="t")
    decoded = decode_stored(encoded.data, Precision.FP8, values.shape)
    assert torch.equal(decoded, values.to(torch.float8_e4m3fn).to(torch.float32))


def test_the_tally_keeps_the_mean_and_the_worst_tensor() -> None:
    tally = RoundingTally()
    for name, loss in (("a", 0.1), ("b", 0.5), ("c", 0.3)):
        tally.add(name, loss)
    tally.add("skipped", None)
    stats = tally.stats()
    assert stats == RoundingStats(measured=3, mean=pytest.approx(0.3), worst=0.5, worst_name="b")  # type: ignore[arg-type]


def test_an_empty_tally_has_nothing_to_report() -> None:
    stats = RoundingTally().stats()
    assert (stats.measured, stats.mean, stats.worst, stats.worst_name) == (0, 0.0, 0.0, None)
    assert rounding_findings(stats, Precision.BF16) == ()


def test_the_warning_threshold_is_ten_percent() -> None:
    assert LOSS_WARNING_THRESHOLD == 0.10
    just_under = RoundingStats(2, 0.05, 0.10, "t")
    over_worst = RoundingStats(2, 0.05, 0.1001, "net.blocks.1.mlp.layer1.weight")
    over_mean = RoundingStats(2, 0.1001, 0.2, "t")
    assert rounding_findings(just_under, Precision.BF16) == ()
    (found,) = rounding_findings(over_worst, Precision.BF16)
    worst = found.message
    assert "net.blocks.1.mlp.layer1.weight" in worst
    assert "fp32" in worst and "probabile" in worst and "--fp32-unet" in worst
    assert "below the resolution of bf16" in worst and "ComfyUI or Krita" in worst
    (found,) = rounding_findings(over_mean, Precision.FP16)
    mean = found.message
    assert "average" in mean and "fp32" in mean and "below the resolution of fp16" in mean
    assert "twice as large" in mean
    assert rounding_findings(over_mean, Precision.FP32) == ()


def test_the_bake_reports_a_lost_update_and_advises_fp32(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="BF16")
    lora = make_lora(tmp_path)
    result, _ = bake(tmp_path, ckpt, [entry(ckpt, lora, 1e-6)])
    assert result.rounding.measured == 280
    assert result.rounding.mean > 0.9
    assert result.rounding.worst == pytest.approx(1.0, abs=1e-3)
    text = " ".join(result.warnings)
    assert "fp32" in text and "rounded away" in text and "probabile" in text


def test_an_fp32_output_loses_nothing(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="BF16")
    lora = make_lora(tmp_path)
    result, _ = bake(tmp_path, ckpt, [entry(ckpt, lora, 1.0)], precision=Precision.FP32)
    assert result.rounding.measured == 0  # an fp32 output is not measured: nothing is rounded
    assert (result.rounding.mean, result.rounding.worst) == (0.0, 0.0)
    assert result.rounding.worst_name is None
    assert not any("rounded away" in text for text in result.warnings)


def test_a_normal_bake_to_bf16_stays_under_the_threshold(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="BF16")
    lora = make_lora(tmp_path)
    result, _ = bake(tmp_path, ckpt, [entry(ckpt, lora, 1.0)])
    assert 0.0 < result.rounding.mean < LOSS_WARNING_THRESHOLD
    assert result.rounding.worst < LOSS_WARNING_THRESHOLD
    assert not any("rounded away" in text for text in result.warnings)


def test_one_badly_rounded_block_names_the_worst_tensor(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="BF16")
    lora = make_lora(tmp_path)
    weights = default_weights(ckpt).with_block(0, 1e-6)
    result, _ = bake(tmp_path, ckpt, [entry(ckpt, lora, 1.0, weights)])
    assert result.rounding.worst > LOSS_WARNING_THRESHOLD
    assert result.rounding.mean < LOSS_WARNING_THRESHOLD
    assert result.rounding.worst_name is not None
    assert result.rounding.worst_name.startswith("net.blocks.0.")
    assert any(result.rounding.worst_name in text for text in result.warnings)


def test_a_non_finite_norm_is_not_measured() -> None:
    original = torch.ones(3)
    nan = torch.tensor([math.nan, 1.0, 1.0])
    assert rounding_loss(original, nan, original) is None  # the update is NaN
    assert rounding_loss(original, torch.ones(3), nan) is None  # the result is NaN
    tally = RoundingTally()
    tally.add("a", rounding_loss(original, nan, original))
    tally.add("b", 0.5)
    assert tally.stats().mean == 0.5


def test_a_read_only_buffer_is_decoded_too() -> None:
    values = torch.tensor([1.0, -2.5, 0.125])
    data = values.to(torch.bfloat16).view(torch.int16).numpy().tobytes()  # bytes: read only
    assert torch.equal(decode_stored(data, Precision.BF16, (3,)), values)


def test_a_writable_buffer_is_not_copied() -> None:
    encoded = encode_tensor(torch.ones(4), Precision.FP32, path=Path("x"), name="t")
    decoded = decode_stored(encoded.data, Precision.FP32, (4,))
    assert decoded.data_ptr() == torch.frombuffer(encoded.data, dtype=torch.float32).data_ptr()


def test_the_precision_of_the_warning_is_the_lossiest_stored_type(tmp_path: Path) -> None:
    from tests.unit.bake_helpers import mixed_types

    ckpt = make_checkpoint(tmp_path)
    mixed = mixed_types(
        ckpt, tmp_path / "mixed.safetensors", {"BF16": "blocks.1.", "F32": "blocks.0."}
    )
    lora = make_lora(tmp_path)
    result, _ = bake(tmp_path, mixed, [entry(mixed, lora, 1e-6)])
    assert any("below the resolution of bf16" in text for text in result.warnings)
    half = mixed_types(ckpt, tmp_path / "half.safetensors", {"F16": "blocks.1."})
    result, _ = bake(tmp_path, half, [entry(half, lora, 1e-6)], name="h.safetensors")
    assert any("below the resolution of fp16" in text for text in result.warnings)
