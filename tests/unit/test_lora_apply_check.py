"""check_bake: the findings before a bake starts."""

import random
import struct
from pathlib import Path

import pytest

from anima_merger.core.arch import LoraNotCheckpoint
from anima_merger.core.io import read_header
from anima_merger.core.lora_apply import LoraEntry, check_bake
from anima_merger.core.lora_apply_errors import LoraNotUsable
from anima_merger.core.precision import Precision
from anima_merger.core.safety import Code, Level, Reliability, SafetyReport
from tests.st_files import write_safetensors
from tests.synthetic import TINY_DIMS, encode_values, lora_layout
from tests.unit.bake_helpers import (
    bake,
    default_weights,
    entry,
    make_checkpoint,
    make_lora,
    request_for,
)


def _codes(report: SafetyReport) -> set[Code]:
    return {f.code for f in report.findings}


def test_a_plain_bake_has_no_findings(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    report = check_bake(request_for(ckpt, [entry(ckpt, lora)]), tmp_path / "out.safetensors")
    assert report.findings == ()


def test_the_text_encoder_modules_left_out_are_counted_per_lora(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    a = make_lora(tmp_path, "a.safetensors", text_encoder=True)
    b = make_lora(tmp_path, "b.safetensors")
    c = make_lora(tmp_path, "c.safetensors", text_encoder=True, seed=5)
    report = check_bake(request_for(ckpt, [entry(ckpt, x) for x in (a, b, c)]))
    left_out = [f for f in report.warnings if f.code is Code.LORA_HAS_TEXT_ENCODER]
    assert len(left_out) == 2
    assert all("196 modules" in f.message for f in left_out)
    assert any("a.safetensors" in f.message for f in left_out)
    assert all("left out" in f.message for f in left_out)
    assert not report.has_errors


def _adapter_lora(path: Path) -> Path:
    """A LoRA with one DiT block module and the unverified llm_adapter.out_proj module."""
    layout = dict(lora_layout(1))
    stem = "lora_unet_blocks_0_self_attn_q_proj"
    layout = {k: v for k, v in layout.items() if k.startswith(stem)}
    name, t = "lora_unet_llm_adapter_out_proj", TINY_DIMS.text
    layout |= {
        f"{name}.alpha": (),
        f"{name}.lora_down.weight": (4, t),
        f"{name}.lora_up.weight": (t, 4),
    }
    rng = random.Random(3)
    data = {}
    for key, shape in layout.items():
        count = 1
        for dim in shape:
            count *= dim
        data[key] = encode_values("F32", count, "random", rng)
        if shape == ():
            data[key] = struct.pack("<f", 4.0)
    tensors = {k: ("F32", s) for k, s in layout.items()}
    return write_safetensors(path, tensors, data=data)


def test_unverified_modules_are_reported_and_applied(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = _adapter_lora(tmp_path / "adapter.safetensors")
    report = check_bake(request_for(ckpt, [entry(ckpt, lora)]))
    (finding,) = [f for f in report.findings if f.code is Code.LORA_UNVERIFIED_MODULES]
    assert finding.level is Level.WARNING
    assert finding.reliability is Reliability.PROBABLE
    assert "1 module" in finding.message
    assert "llm_adapter" in finding.message
    result, _ = bake(tmp_path, ckpt, [entry(ckpt, lora)], precision=Precision.FP32)
    assert result.stats.changed == 2  # the block module and the adapter module
    assert any("llm_adapter" in text for text in result.warnings)


def test_the_same_lora_twice_is_a_warning_that_says_the_effects_add_up(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    report = check_bake(request_for(ckpt, [entry(ckpt, lora, 0.5), entry(ckpt, lora, 0.25)]))
    (finding,) = report.warnings
    assert finding.code is Code.SAME_FILE_TWICE
    assert "add up" in finding.message


def test_the_adaln_factor_has_no_effect_without_adaln_modules(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    weights = default_weights(ckpt).with_component("adaln", 0.5)
    report = check_bake(request_for(ckpt, [entry(ckpt, lora, 1.0, weights)]))
    assert Code.LORA_WITHOUT_ADALN in _codes(report)


def test_a_turbo_lora_and_a_turbo_checkpoint_are_warned(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, "model-turbo.safetensors")
    lora = make_lora(tmp_path, "my-turbo-lora.safetensors")
    report = check_bake(request_for(ckpt, [entry(ckpt, lora)]))
    assert {Code.TURBO, Code.TURBO_LORA} <= _codes(report)


def test_a_lora_that_is_not_a_lora_names_the_file(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    other = make_checkpoint(tmp_path, "other.safetensors")
    request = request_for(ckpt, [LoraEntry(read_header(other), 1.0, default_weights(ckpt))])
    with pytest.raises(LoraNotUsable) as error:
        check_bake(request)
    assert "other.safetensors" in str(error.value)


def test_a_lora_given_as_the_checkpoint_is_refused(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = make_lora(tmp_path)
    with pytest.raises(LoraNotCheckpoint):
        check_bake(request_for(lora, [entry(ckpt, lora)]))


def test_the_destination_is_checked(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    request = request_for(ckpt, [entry(ckpt, lora)])
    for bad in (ckpt, lora, tmp_path / "no_such_folder" / "out.safetensors", tmp_path / "x.bin"):
        report = check_bake(request, bad)
        assert Code.DESTINATION_REFUSED in _codes(report), bad
    existing = tmp_path / "exists.safetensors"
    existing.write_bytes(b"x")
    assert Code.DESTINATION_REFUSED in _codes(check_bake(request, existing))


def test_leftover_partial_files_are_a_warning(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    (tmp_path / "out.safetensors.0123456789abcdef.partial").write_bytes(b"x")
    report = check_bake(request_for(ckpt, [entry(ckpt, lora)]), tmp_path / "out.safetensors")
    assert Code.LEFTOVER_PARTIALS in _codes(report)
    assert not report.has_errors


def test_a_name_that_cannot_be_recorded_is_a_warning(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = make_lora(tmp_path, "odd‮name.safetensors")
    report = check_bake(request_for(ckpt, [entry(ckpt, lora)]))
    assert Code.RECORDED_NAME_DIFFERS in _codes(report)
