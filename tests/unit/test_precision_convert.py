"""M1.4 part B: convert_precision rewrites a checkpoint or a LoRA one tensor at a time."""

import dataclasses
import struct
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

import anima_merger.core.io_write as io_write_module
from anima_merger.core.arch import detect_anima
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import ScaledFp8File, read_header
from anima_merger.core.io_tensor_data import TensorReadError
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_format import IdentifiedLora, identify_lora
from anima_merger.core.precision import (
    Fp8NotAllowed,
    Precision,
    PrecisionOverflow,
    PrecisionResult,
    UnsupportedSource,
    convert_precision,
)
from tests.st_files import write_safetensors
from tests.synthetic import TINY_DIMS, LoraFormat, write_checkpoint, write_lora
from tests.unit.conversion_helpers import (
    f32_bytes,
    names_in_dir,
    poke_f32,
    reference_tensors,
    stored,
    write_reversed,
)
from tests.unit.lora_convert_helpers import poke, rewrite

TORCH_DTYPES = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
}
SAFETENSORS_NAMES = {Precision.FP32: "F32", Precision.BF16: "BF16", Precision.FP16: "F16"}


def decode(dtype: str, raw: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(raw), dtype=TORCH_DTYPES[dtype]).to(torch.float32)


def expected_bytes(source_dtype: str, raw: bytes, target: str) -> bytes:
    """What the conversion must give, computed with torch directly (not with the app)."""
    values = torch.frombuffer(bytearray(raw), dtype=TORCH_DTYPES[source_dtype])
    converted = values.to(torch.float32).to(TORCH_DTYPES[target])
    return converted.view(torch.uint8).numpy().tobytes()


def convert(
    source: Path, name: str, target: Precision, **options: object
) -> tuple[PrecisionResult, Path]:
    dest = source.parent / name
    result = convert_precision(read_header(source), dest, target, protected=[source], **options)  # type: ignore[arg-type]
    return result, dest


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    return write_checkpoint(
        tmp_path / "ckpt.safetensors",
        blocks=28,
        dtype="F32",
        values="random",
        seed=3,
        metadata={"note": "kept", "modelspec.title": "tiny"},
    )


# --- checkpoints -------------------------------------------------------------------------


@pytest.mark.parametrize("target", [Precision.BF16, Precision.FP16, Precision.FP32])
def test_a_checkpoint_is_converted_with_torch_rounding(checkpoint: Path, target: Precision) -> None:
    result, dest = convert(checkpoint, "out.safetensors", target)

    assert result.path == dest
    assert result.warnings == ()
    source, converted = stored(checkpoint), stored(dest)
    assert list(converted) == list(source)
    for key, (dtype, shape, raw) in source.items():
        new_dtype, new_shape, new_raw = converted[key]
        assert (new_dtype, new_shape) == (SAFETENSORS_NAMES[target], shape)
        assert new_raw == expected_bytes(dtype, raw, new_dtype)
    detect_anima(read_header(dest))  # still an Anima checkpoint


def test_the_metadata_is_kept(checkpoint: Path) -> None:
    _, dest = convert(checkpoint, "out.safetensors", Precision.BF16)
    assert dict(read_header(dest).metadata) == {"note": "kept", "modelspec.title": "tiny"}


def test_bf16_to_fp32_to_bf16_is_identical(tmp_path: Path) -> None:
    source = write_checkpoint(
        tmp_path / "bf16.safetensors", blocks=28, dtype="BF16", values="random", seed=5
    )
    _, wide = convert(source, "wide.safetensors", Precision.FP32)
    _, back = convert(wide, "back.safetensors", Precision.BF16)
    assert stored(back) == stored(source)
    assert dict(read_header(back).metadata) == dict(read_header(source).metadata)


def test_fp16_round_trip_through_fp32_is_exact(tmp_path: Path) -> None:
    source = write_checkpoint(
        tmp_path / "f16.safetensors", blocks=28, dtype="F16", values="random", seed=6
    )
    _, wide = convert(source, "wide.safetensors", Precision.FP32)
    _, back = convert(wide, "back.safetensors", Precision.FP16)
    assert stored(back) == stored(source)


def test_fp32_to_bf16_to_fp32_is_the_bf16_rounding(checkpoint: Path) -> None:
    _, narrow = convert(checkpoint, "narrow.safetensors", Precision.BF16)
    _, wide = convert(narrow, "wide.safetensors", Precision.FP32)
    original_tensors, wide_tensors = stored(checkpoint), stored(wide)
    for key, (_, _, raw) in original_tensors.items():
        original = decode("F32", raw)
        got = decode("F32", wide_tensors[key][2])
        assert torch.allclose(got, original, rtol=2**-8, atol=0)  # 8 bits of mantissa


def test_the_output_is_read_by_the_reference_library(checkpoint: Path) -> None:
    _, dest = convert(checkpoint, "out.safetensors", Precision.FP16)
    reference = reference_tensors(dest)
    source = reference_tensors(checkpoint)
    assert set(reference) == set(source)
    for key, tensor in reference.items():
        assert tensor.dtype == torch.float16
        assert torch.equal(tensor, source[key].to(torch.float16))


@pytest.mark.parametrize("blocks", [28, 40])
def test_fp8_checkpoint(tmp_path: Path, blocks: int) -> None:
    source = write_checkpoint(
        tmp_path / "ckpt.safetensors", blocks=blocks, dtype="F32", values="random", seed=2
    )
    result, dest = convert(source, "out.safetensors", Precision.FP8)

    converted = stored(dest)
    for key, (dtype, _, raw) in stored(source).items():
        new_dtype, _, new_raw = converted[key]
        assert new_dtype == "F8_E4M3"
        assert new_raw == expected_bytes(dtype, raw, "F8_E4M3")
    reference = reference_tensors(dest)
    assert all(t.dtype == torch.float8_e4m3fn for t in reference.values())
    detect_anima(read_header(dest))
    assert len(result.warnings) == 1
    assert "not verified" in result.warnings[0]


def test_the_fp8_warning_is_the_share_measured_on_this_file(checkpoint: Path) -> None:
    result, dest = convert(checkpoint, "out.safetensors", Precision.FP8)
    nonzero = zeroed = 0
    converted = stored(dest)
    for key, (_, _, raw) in stored(checkpoint).items():
        original = decode("F32", raw)
        after = decode("F8_E4M3", converted[key][2])
        nonzero += int((original != 0).sum())
        zeroed += int(((original != 0) & (after == 0)).sum())
    assert nonzero > 0
    assert f"{100 * zeroed / nonzero:.1f}%" in result.warnings[0]
    assert f"{zeroed} of {nonzero}" in result.warnings[0]


def test_an_all_zero_checkpoint_to_fp8_still_warns(tmp_path: Path) -> None:
    source = write_checkpoint(tmp_path / "zeros.safetensors", blocks=28, dtype="BF16")
    result, _ = convert(source, "out.safetensors", Precision.FP8)
    assert "0.0%" in result.warnings[0]


def test_fp8_to_bf16_reads_the_stored_fp8_values(tmp_path: Path) -> None:
    source = write_checkpoint(
        tmp_path / "f32.safetensors", blocks=28, dtype="F32", values="random", seed=4
    )
    _, small = convert(source, "fp8.safetensors", Precision.FP8)
    _, wide = convert(small, "bf16.safetensors", Precision.BF16)
    widened = stored(wide)
    for key, (_, _, raw) in stored(small).items():
        assert widened[key][2] == expected_bytes("F8_E4M3", raw, "BF16")


def test_a_value_that_overflows_in_fp8_names_the_tensor_and_leaves_nothing(
    checkpoint: Path, tmp_path: Path
) -> None:
    key = "net.blocks.1.mlp.layer1.weight"
    poke_f32(checkpoint, key, 3, 1000.0)
    with pytest.raises(PrecisionOverflow) as caught:
        convert(checkpoint, "out.safetensors", Precision.FP8)
    assert key in str(caught.value)
    assert names_in_dir(tmp_path) == ["ckpt.safetensors"]


@pytest.mark.parametrize("target", [Precision.FP16, Precision.BF16])
def test_a_value_that_overflows_in_16_bits_is_an_error(
    checkpoint: Path, tmp_path: Path, target: Precision
) -> None:
    key = "net.blocks.0.self_attn.q_proj.weight"
    poke_f32(checkpoint, key, 0, 7e4 if target is Precision.FP16 else 3.4028234e38)
    with pytest.raises(PrecisionOverflow, match=key):
        convert(checkpoint, "out.safetensors", target)
    assert names_in_dir(tmp_path) == ["ckpt.safetensors"]


def test_fp16_underflow_is_a_warning_not_an_error(checkpoint: Path) -> None:
    poke_f32(checkpoint, "net.blocks.0.self_attn.q_proj.weight", 0, 1e-9)
    result, _ = convert(checkpoint, "out.safetensors", Precision.FP16)
    assert len(result.warnings) == 1
    assert "rounded to zero" in result.warnings[0]
    assert "fp16" in result.warnings[0]


def test_bf16_without_losses_has_no_warnings(checkpoint: Path) -> None:
    result, _ = convert(checkpoint, "out.safetensors", Precision.BF16)
    assert result.warnings == ()


# --- fp8 is for checkpoints only ----------------------------------------------------------


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_fp8_is_refused_for_a_lora_with_why_and_what_to_do(tmp_path: Path, fmt: LoraFormat) -> None:
    source = write_lora(
        tmp_path / "lora.safetensors",
        blocks=28,
        fmt=fmt,
        dtype="F32",
        values="random",
    )
    with pytest.raises(Fp8NotAllowed) as caught:
        convert(source, "out.safetensors", Precision.FP8)
    text = str(caught.value)
    assert str(source) in text
    assert "LoRA" in text
    assert "14%" in text and "6.5%" in text  # measured on a real LoRA
    assert "fp16" in text and "bf16" in text  # what to do instead
    assert "not verified" in text
    assert names_in_dir(tmp_path) == ["lora.safetensors"]


def test_fp8_is_refused_for_a_file_that_is_not_an_anima_checkpoint(tmp_path: Path) -> None:
    source = write_safetensors(tmp_path / "x.safetensors", {"w": ("F32", (2,))})
    with pytest.raises(UnsupportedSource, match="not an Anima checkpoint"):
        convert(source, "out.safetensors", Precision.FP8)
    assert names_in_dir(tmp_path) == ["x.safetensors"]


@pytest.mark.parametrize("target", [Precision.BF16, Precision.FP8])
@pytest.mark.parametrize("key", ["scaled_fp8", "net.blocks.0.mlp.layer1.scale_weight"])
def test_a_comfyui_fp8_scaled_file_is_refused(tmp_path: Path, target: Precision, key: str) -> None:
    source = write_safetensors(
        tmp_path / "scaled.safetensors", {"w": ("F8_E4M3", (2,)), key: ("F32", (1,))}
    )
    with pytest.raises(ScaledFp8File, match="scale"):
        convert(source, "out.safetensors", target)
    assert names_in_dir(tmp_path) == ["scaled.safetensors"]


# --- LoRA ---------------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
@pytest.mark.parametrize("target", [Precision.BF16, Precision.FP16, Precision.FP32])
def test_a_lora_keeps_being_a_lora_with_the_same_alpha(
    tmp_path: Path, fmt: str, target: Precision
) -> None:
    source = write_lora(
        tmp_path / "lora.safetensors",
        blocks=28,
        fmt=fmt,  # type: ignore[arg-type]
        dtype="F32",
        alpha=1.0 if fmt == "kohya" else None,
        values="random",
        seed=8,
    )
    before = identify_lora(read_header(source))
    _, dest = convert(source, "out.safetensors", target)
    after = identify_lora(read_header(dest))

    assert isinstance(before, IdentifiedLora) and isinstance(after, IdentifiedLora)
    assert after.parsed.file_format == fmt
    assert [m.target.module for m in after.parsed.modules] == [
        m.target.module for m in before.parsed.modules
    ]
    assert [m.alpha for m in after.parsed.modules] == [m.alpha for m in before.parsed.modules]
    for _, (dtype, _, _) in stored(dest).items():
        assert dtype == SAFETENSORS_NAMES[target]


def test_a_lora_with_a_text_encoder_part_and_adaln_is_converted(tmp_path: Path) -> None:
    source = write_lora(
        tmp_path / "lora.safetensors",
        blocks=28,
        modules="with_adaln",
        text_encoder=True,
        dtype="F32",
        values="random",
    )
    _, dest = convert(source, "out.safetensors", Precision.BF16)
    verdict = identify_lora(read_header(dest))
    assert isinstance(verdict, IdentifiedLora)
    assert verdict.parsed.text_encoder_modules
    assert "adaln" in {c for c in verdict.parsed.components}


def test_a_40_block_lora_is_converted(tmp_path: Path) -> None:
    source = write_lora(
        tmp_path / "lora.safetensors", blocks=40, dtype="F32", values="random", alpha=1.0
    )
    _, dest = convert(source, "out.safetensors", Precision.FP16)
    verdict = identify_lora(read_header(dest))
    assert isinstance(verdict, IdentifiedLora)
    assert verdict.generation.blocks == 40


def test_a_lora_overflowing_fp16_is_refused(tmp_path: Path) -> None:
    source = write_lora(tmp_path / "lora.safetensors", blocks=28, dtype="F32", values="random")
    key = next(k for k in stored(source) if k.endswith("lora_down.weight"))
    poke_f32(source, key, 0, 1e6)
    with pytest.raises(PrecisionOverflow, match=key):
        convert(source, "out.safetensors", Precision.FP16)


# --- copies byte for byte, order, odd files ---------------------------------------------


HEAD = TINY_DIMS.head
ODD = {  # tensors of a checkpoint that get an unusual dtype: name -> (dtype, bytes per value)
    "net.blocks.0.self_attn.q_norm.weight": ("I32", 4),
    "net.blocks.0.self_attn.k_norm.weight": ("F8_E8M0", 1),
    "net.blocks.0.cross_attn.q_norm.weight": ("BOOL", 1),
    "net.blocks.1.self_attn.q_norm.weight": ("BF16", 2),
    "net.blocks.1.self_attn.k_norm.weight": ("F64", 8),
}
ODD_BYTES = {
    "I32": struct.pack(f"<{HEAD}i", *range(-1, HEAD - 1)),
    "F8_E8M0": bytes(range(0x7F, 0x7F + HEAD)),
    "BOOL": bytes([1, 0, 1][:HEAD] + [1] * (HEAD - 3)),
    "BF16": b"".join(struct.pack("<H", 0x3F80 + i) for i in range(HEAD)),
    "F64": struct.pack(f"<{HEAD}d", *[0.5 * (i + 1) for i in range(HEAD)]),
}


def odd_checkpoint(tmp_path: Path) -> Path:
    """A checkpoint where some small tensors have dtypes that are not weights, or are not F32."""
    base = write_checkpoint(
        tmp_path / "base.safetensors", blocks=28, dtype="F32", values="random", metadata={"k": "v"}
    )

    def change(
        name: str, dtype: str, shape: tuple[int, ...], raw: bytes
    ) -> tuple[str, str, tuple[int, ...], bytes]:
        if name not in ODD:
            return name, dtype, shape, raw
        kind = ODD[name][0]
        return name, kind, shape, ODD_BYTES[kind]

    return rewrite(base, tmp_path / "odd.safetensors", change)


def test_tensors_that_do_not_change_are_copied_byte_for_byte(tmp_path: Path) -> None:
    source = odd_checkpoint(tmp_path)
    _, dest = convert(source, "out.safetensors", Precision.BF16)
    before, after = stored(source), stored(dest)

    for key, (kind, _) in ODD.items():
        if kind in ("I32", "F8_E8M0", "BOOL", "BF16"):
            assert after[key] == before[key], key
    double = "net.blocks.1.self_attn.k_norm.weight"
    expected = torch.tensor([0.5 * (i + 1) for i in range(HEAD)]).to(torch.bfloat16)
    assert after[double] == ("BF16", (HEAD,), expected.view(torch.uint8).numpy().tobytes())
    assert dict(read_header(dest).metadata) == {"k": "v"}


def test_a_nan_in_a_tensor_that_must_be_converted_is_refused(
    checkpoint: Path, tmp_path: Path
) -> None:
    poke(checkpoint, "net.blocks.0.self_attn.q_proj.weight", 0, f32_bytes(float("nan")))
    with pytest.raises(TensorReadError, match="NaN"):
        convert(checkpoint, "out.safetensors", Precision.BF16)
    assert names_in_dir(tmp_path) == ["ckpt.safetensors"]


def test_the_output_follows_the_data_order_of_the_source_not_its_json_order(
    checkpoint: Path,
) -> None:
    reversed_file = write_reversed(checkpoint.parent / "rev.safetensors", stored(checkpoint), {})
    assert list(read_header(reversed_file).tensors) == list(reversed(list(stored(checkpoint))))
    _, dest = convert(reversed_file, "out.safetensors", Precision.FP16)
    assert list(stored(dest)) == list(stored(checkpoint))
    assert dict(read_header(dest).metadata) == {}


# --- jobs: progress, cancel, errors, laziness ---------------------------------------------


def test_progress_counts_the_bytes_written(checkpoint: Path) -> None:
    calls: list[tuple[int, int]] = []
    _, dest = convert(
        checkpoint, "out.safetensors", Precision.BF16, progress=lambda d, t: calls.append((d, t))
    )
    total = sum(len(raw) for _, _, raw in stored(dest).values())
    assert calls[-1] == (total, total)
    assert [done for done, _ in calls] == sorted(done for done, _ in calls)


def test_cancel_leaves_nothing_behind(checkpoint: Path, tmp_path: Path) -> None:
    seen = {"n": 0}

    def cancel() -> bool:
        seen["n"] += 1
        return seen["n"] > 3

    with pytest.raises(Cancelled):
        convert(checkpoint, "out.safetensors", Precision.BF16, cancel=cancel)
    assert names_in_dir(tmp_path) == ["ckpt.safetensors"]


def test_a_source_that_ends_early_leaves_nothing_behind(checkpoint: Path, tmp_path: Path) -> None:
    header = read_header(checkpoint)
    checkpoint.write_bytes(checkpoint.read_bytes()[:-100])
    with pytest.raises(Exception) as caught:  # FileChanged: the size differs from the header
        convert_precision(
            header, tmp_path / "out.safetensors", Precision.BF16, protected=[checkpoint]
        )
    assert "changed" in str(caught.value)
    assert names_in_dir(tmp_path) == ["ckpt.safetensors"]


def test_the_source_is_never_the_destination(checkpoint: Path) -> None:
    with pytest.raises(SafeWriteError):
        convert_precision(
            read_header(checkpoint), checkpoint, Precision.BF16, protected=[checkpoint]
        )


def test_an_existing_destination_is_not_overwritten(checkpoint: Path, tmp_path: Path) -> None:
    other = tmp_path / "out.safetensors"
    other.write_bytes(b"mine")
    with pytest.raises(SafeWriteError):
        convert(checkpoint, "out.safetensors", Precision.BF16)
    assert other.read_bytes() == b"mine"


def test_tensors_are_handed_to_the_writer_lazily(
    checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}
    real = io_write_module.write_safetensors

    def spy(dest: Path, plan: object, tensors: Iterator[object], **kwargs: object) -> Path:
        captured["tensors"] = tensors
        captured["plan_size"] = len(plan)  # type: ignore[arg-type]
        return real(dest, plan, tensors, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("anima_merger.core.precision.write_safetensors", spy)
    convert(checkpoint, "out.safetensors", Precision.BF16)
    assert isinstance(captured["tensors"], Iterator)  # a generator, never a list of tensors
    assert captured["plan_size"] == len(stored(checkpoint))


def test_the_result_is_immutable(checkpoint: Path) -> None:
    result, _ = convert(checkpoint, "out.safetensors", Precision.BF16)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.path = Path("x")  # type: ignore[misc]
