"""Edges of a bake: odd stored types, copied weights, zero updates and numbers that do not fit."""

import struct
from pathlib import Path

import pytest
import torch

from anima_merger.core.io import read_header
from anima_merger.core.lora_apply import check_bake
from anima_merger.core.lora_apply_plan import build_bake_plan
from anima_merger.core.lora_apply_prepare import prepare
from anima_merger.core.lora_delta_errors import InvalidDeltaValue, LoraGenerationMismatch
from anima_merger.core.lora_findings import file_identity as _identity
from anima_merger.core.merge_errors import StoredDtypeNotSupported
from anima_merger.core.precision import Precision
from anima_merger.core.safety import Code
from tests.st_files import write_safetensors
from tests.unit.bake_helpers import (
    bake,
    entry,
    make_checkpoint,
    make_lora,
    request_for,
    retyped,
)
from tests.unit.conversion_helpers import reference_tensors, stored
from tests.unit.lora_delta_helpers import CopyingWeights

QKEY = "net.blocks.0.self_attn.q_proj.weight"


def _huge_lora(path: Path, value: float) -> Path:
    """A LoRA with one module whose factors are so large that the update overflows float32."""
    stem = "lora_unet_blocks_0_self_attn_q_proj"
    shapes = {
        f"{stem}.alpha": (),
        f"{stem}.lora_down.weight": (2, 8),
        f"{stem}.lora_up.weight": (8, 2),
    }
    data = {
        f"{stem}.alpha": struct.pack("<f", 2.0),
        f"{stem}.lora_down.weight": struct.pack("<16f", *([value] * 16)),
        f"{stem}.lora_up.weight": struct.pack("<16f", *([value] * 16)),
    }
    return write_safetensors(path, {k: ("F32", s) for k, s in shapes.items()}, data=data)


def test_an_update_that_does_not_fit_float32_is_refused_and_nothing_is_left(
    tmp_path: Path,
) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = _huge_lora(tmp_path / "huge.safetensors", 1e30)
    with pytest.raises(InvalidDeltaValue) as error:
        bake(tmp_path, ckpt, [entry(ckpt, lora)])
    assert QKEY in str(error.value) and "very large strength or block weight" in str(error.value)
    assert "Only if" in str(error.value) and "damaged" in str(error.value)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("out")]


def test_a_factor_beyond_float32_is_refused_before_anything_is_read(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = make_lora(tmp_path, alpha=1e5)
    with pytest.raises(InvalidDeltaValue) as error:
        check_bake(request_for(ckpt, [entry(ckpt, lora, 1e300)]))
    assert "3.4e38" in str(error.value) and "very large strength or block weight" in str(
        error.value
    )


def test_weights_that_copy_every_tensor_apply_no_update(tmp_path: Path) -> None:
    from anima_merger.core.arch import detect_anima

    ckpt = make_checkpoint(tmp_path, dtype="BF16")
    lora = make_lora(tmp_path)
    weights = CopyingWeights(detect_anima(read_header(ckpt)).profile)
    result, out = bake(tmp_path, ckpt, [entry(ckpt, lora, 1.0, weights)])
    assert stored(out) == stored(ckpt)
    assert result.stats.changed == 0
    assert result.stats.skipped_copy_weights == 280
    assert result.stats.skipped_weight_zero == 0


def test_an_alpha_of_zero_changes_nothing_and_is_not_measured(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    lora = make_lora(tmp_path, alpha=0.0)
    result, out = bake(tmp_path, ckpt, [entry(ckpt, lora)], precision=Precision.FP32)
    assert result.stats.changed == 280
    assert result.rounding.measured == 0
    ours, theirs = reference_tensors(out), reference_tensors(ckpt)
    assert all(torch.equal(ours[k], theirs[k]) for k in theirs)


def test_a_checkpoint_stored_as_float64_needs_a_precision(tmp_path: Path) -> None:
    source = make_checkpoint(tmp_path)
    wide = retyped(source, tmp_path / "wide.safetensors", {QKEY: "F64"})
    lora = make_lora(tmp_path)
    with pytest.raises(StoredDtypeNotSupported) as error:
        bake(tmp_path, wide, [entry(wide, lora)])
    assert "Choose a precision" in str(error.value) and "blocks.0.self_attn.q_proj" in str(
        error.value
    )
    result, out = bake(tmp_path, wide, [entry(wide, lora)], precision=Precision.FP32)
    assert stored(out)[QKEY][0] == "F32" and result.stats.changed == 280


def test_a_tensor_that_is_not_a_float_weight_is_copied_as_it_is(tmp_path: Path) -> None:
    source = make_checkpoint(tmp_path)
    key = "net.t_embedding_norm.weight"
    odd = retyped(source, tmp_path / "odd.safetensors", {key: "I64"})
    lora = make_lora(tmp_path)
    _, out = bake(tmp_path, odd, [entry(odd, lora)], precision=Precision.BF16)
    assert stored(out)[key] == stored(odd)[key]
    assert stored(out)[key][0] == "I64"


def test_a_lora_made_for_more_blocks_cannot_be_planned(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=28)
    lora = make_lora(tmp_path, blocks=40)
    request = request_for(ckpt, [entry(ckpt, lora)])
    with pytest.raises(LoraGenerationMismatch):
        build_bake_plan(request, prepare(request))


def test_a_file_that_cannot_be_stat_is_identified_by_its_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing.safetensors"
    assert _identity(missing) == missing
    here = make_lora(tmp_path)
    assert isinstance(_identity(here), tuple)


def test_buffers_keep_their_type_when_a_precision_is_chosen(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, blocks=40, dtype="BF16")
    lora = make_lora(tmp_path, blocks=40)
    result, out = bake(tmp_path, ckpt, [entry(ckpt, lora)], precision=Precision.FP32)
    kept = [k for k, (dtype, _, _) in stored(out).items() if dtype == "BF16"]
    assert kept and all("pos_embedder" in k for k in kept)
    assert any("keep their stored type (BF16)" in text for text in result.warnings)
    assert Code.PRECISION_KEPT_TYPE in {finding.code for finding in result.findings}


def test_a_turbo_checkpoint_is_reported_once_for_several_loras(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, "model-turbo.safetensors")
    a, b = make_lora(tmp_path, "a.safetensors"), make_lora(tmp_path, "b.safetensors", seed=7)
    report = check_bake(request_for(ckpt, [entry(ckpt, a), entry(ckpt, b)]))
    assert [f.code for f in report.findings].count(Code.TURBO) == 1
