"""M1.4 review items 6, 7, 8 and 9: stale hashes, baking losses, alpha round trips, fp8 notes."""

import struct
from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from anima_merger.core.precision import Precision, convert_precision
from anima_merger.core.safety_types import Code
from tests.st_files import write_safetensors
from tests.synthetic import checkpoint_layout, write_checkpoint
from tests.unit.conversion_helpers import stored
from tests.unit.lora_convert_helpers import (
    convert,
    effective_updates,
    identified,
    kohya_lora,
    peft_lora,
    poke,
    with_alpha,
    without_alpha,
)

HASHES = {
    "sshs_model_hash": "a" * 64,
    "sshs_legacy_hash": "b" * 8,
    "modelspec.hash_sha256": "0x" + "c" * 64,
}
OTHER = {"ss_network_dim": "2", "note": "kept"}
ALL = {**HASHES, **OTHER}


def meta(path: Path) -> dict[str, str]:
    return dict(read_header(path).metadata)


# --- item 6 ----------------------------------------------------------------------------------


def checkpoint(tmp_path: Path, dtype: str = "F32") -> Path:
    return write_checkpoint(
        tmp_path / "ckpt.safetensors",
        blocks=28,
        dtype=dtype,  # type: ignore[arg-type]
        values="random",
        metadata=ALL,
    )


def run(source: Path, target: Precision) -> Path:
    dest = source.parent / "out.safetensors"
    convert_precision(read_header(source), dest, target, protected=[source])
    return dest


def test_a_precision_conversion_that_changes_data_removes_the_hashes(tmp_path: Path) -> None:
    assert meta(run(checkpoint(tmp_path), Precision.BF16)) == OTHER


def test_a_precision_conversion_that_copies_every_tensor_keeps_the_hashes(tmp_path: Path) -> None:
    assert meta(run(checkpoint(tmp_path), Precision.FP32)) == ALL


def test_a_pure_rename_keeps_the_data_hashes_and_drops_the_legacy_one(tmp_path: Path) -> None:
    source = peft_lora(tmp_path / "a.safetensors", dtype="BF16", metadata=ALL)
    _, dest = convert(source, "b.safetensors", "kohya")
    expected = {k: v for k, v in ALL.items() if k != "sshs_legacy_hash"}
    assert {k: v for k, v in meta(dest).items() if k in ALL} == expected
    assert meta(dest)["ss_network_dim"] == "2"


def test_baking_removes_all_the_hashes(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype="BF16", alpha=4.0, metadata=ALL)
    _, dest = convert(source, "b.safetensors", "peft")
    assert not set(HASHES) & set(meta(dest))
    assert meta(dest)["ss_network_dim"] == "2"
    assert meta(dest)["note"] == "kept"


def test_dropping_alpha_tensors_changes_the_data_even_without_baking(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype="BF16", alpha=2.0, metadata=ALL)  # =rank
    _, dest = convert(source, "b.safetensors", "peft")
    assert not set(HASHES) & set(meta(dest))


def test_a_kohya_file_without_alpha_tensors_keeps_the_data_hashes(tmp_path: Path) -> None:
    full = kohya_lora(tmp_path / "full.safetensors", dtype="BF16", metadata=ALL)
    source = without_alpha(full, tmp_path / "a.safetensors")
    _, dest = convert(source, "b.safetensors", "peft")
    assert meta(dest)["sshs_model_hash"] == HASHES["sshs_model_hash"]
    assert meta(dest)["modelspec.hash_sha256"] == HASHES["modelspec.hash_sha256"]
    assert "sshs_legacy_hash" not in meta(dest)


# --- item 7 ----------------------------------------------------------------------------------


def test_the_baking_counts_values_it_rounds_to_zero(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype="F16", alpha=2.0**-6)  # scale 2^-7
    module = identified(source).parsed.modules[0]
    poke(source, module.up_key, 0, struct.pack("<H", 1))  # the smallest F16, 6e-8
    result, _ = convert(source, "b.safetensors", "peft")
    assert len(result.warnings) == 1
    assert "multiplied" in result.warnings[0]
    assert result.findings[0].code is Code.CONVERT_ALPHA_FOLDED
    assert "rounded to zero" in result.warnings[0]
    assert "1 of" in result.warnings[0]


def test_the_baking_without_losses_does_not_mention_zeroes(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype="F32", alpha=4.0)
    result, _ = convert(source, "b.safetensors", "peft")
    assert "rounded to zero" not in result.warnings[0]


# --- item 8 ----------------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [1.0, 2.0])  # rank 2: scale 0.5 and scale 1
def test_a_peft_file_with_alpha_tensors_does_not_come_back_identical(
    tmp_path: Path, alpha: float
) -> None:
    plain = peft_lora(tmp_path / "plain.safetensors", dtype="F32")
    source = with_alpha(plain, tmp_path / "a.safetensors", alpha=alpha)
    _, kohya = convert(source, "b.safetensors", "kohya")
    _, back = convert(kohya, "c.safetensors", "peft")

    before, after = stored(source), stored(back)
    assert any(key.endswith(".alpha") for key in before)
    assert not any(key.endswith(".alpha") for key in after)  # the alphas were baked on the way
    assert after != before
    same_up = [after[k] == before[k] for k in after if k.endswith("lora_B.weight")]
    assert all(same_up) == (alpha == 2.0)  # scale 1: up untouched
    original, round_trip = effective_updates(source), effective_updates(back)
    for module, expected in original.items():
        assert round_trip[module].allclose(expected, rtol=1e-6, atol=1e-9)


# --- item 9 ----------------------------------------------------------------------------------


def test_fp8_from_a_source_that_is_already_fp8_has_no_zero_of_zero_warning(tmp_path: Path) -> None:
    tensors = {k: ("F8_E4M3", s) for k, s in checkpoint_layout(28).items()}
    source = write_safetensors(tmp_path / "f8.safetensors", tensors)
    dest = tmp_path / "out.safetensors"
    result = convert_precision(read_header(source), dest, Precision.FP8, protected=[source])
    assert len(result.warnings) == 1
    assert "0 of 0" not in result.warnings[0]
    assert "already" in result.warnings[0]
