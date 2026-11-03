"""M1.4 review items 2, 3 and 4: finite checks on raw copies, F64 narrowing, source scope."""

import struct
from pathlib import Path

import pytest

from anima_merger.core.io import SafetensorsHeader, ScaledFp8File, read_header
from anima_merger.core.io_tensor_data import TensorReadError, open_tensors
from anima_merger.core.lora_format.convert import convert_lora_format
from anima_merger.core.precision import Precision, PrecisionError, convert_precision
from tests.st_files import write_safetensors
from tests.synthetic import checkpoint_layout, lora_layout, write_checkpoint, write_lora
from tests.unit.conversion_helpers import names_in_dir
from tests.unit.inspect_helpers import write_text_encoder
from tests.unit.lora_convert_helpers import peft_lora, poke, rewrite

KEY = "net.blocks.0.self_attn.q_proj.weight"
NORM = "net.blocks.0.self_attn.q_norm.weight"  # shape (head,)


def one(path: Path, dtype: str, raw: bytes) -> SafetensorsHeader:
    write_safetensors(path, {"a": (dtype, (2,))}, data={"a": raw})
    return read_header(path)


# --- item 2: read_raw checks finiteness by default ------------------------------------------

BAD = {
    "F32": struct.pack("<2f", 1.0, float("nan")),
    "BF16": b"\x80\x3f\xc0\x7f",
    "F16": b"\x00\x3c\x00\x7c",
    "F8_E4M3": bytes([0x38, 0x7F]),
    "F64": struct.pack("<2d", 1.0, float("inf")),
}


@pytest.mark.parametrize("dtype", list(BAD))
def test_read_raw_refuses_nan_and_infinity_by_default(tmp_path: Path, dtype: str) -> None:
    header = one(tmp_path / "a.safetensors", dtype, BAD[dtype])
    with open_tensors(header) as reader, pytest.raises(TensorReadError) as caught:
        reader.read_raw("a")
    assert "holds NaN or infinite values" in caught.value.problem


@pytest.mark.parametrize("dtype", list(BAD))
def test_read_raw_can_opt_out_of_the_check(tmp_path: Path, dtype: str) -> None:
    header = one(tmp_path / "a.safetensors", dtype, BAD[dtype])
    with open_tensors(header) as reader:
        assert reader.read_raw("a", require_finite=False) == BAD[dtype]


@pytest.mark.parametrize("dtype", ["I32", "BOOL", "U8", "F8_E8M0"])
def test_read_raw_does_not_check_other_dtypes(tmp_path: Path, dtype: str) -> None:
    raw = b"\xff\xff\xff\xff\xff\xff\xff\xff"[: 2 * {"I32": 4}.get(dtype, 1)]
    header = one(tmp_path / "a.safetensors", dtype, raw)
    with open_tensors(header) as reader:
        assert reader.read_raw("a") == raw


def checkpoint_in(tmp_path: Path, dtype: str) -> Path:
    if dtype == "F8_E4M3":
        tensors = {k: ("F8_E4M3", s) for k, s in checkpoint_layout(28).items()}
        return write_safetensors(tmp_path / "ckpt.safetensors", tensors)
    return write_checkpoint(tmp_path / "ckpt.safetensors", blocks=28, dtype=dtype, values="random")  # type: ignore[arg-type]


COPY_CASES = [
    ("F32", Precision.FP32, struct.pack("<f", float("nan"))),
    ("BF16", Precision.BF16, b"\xc0\x7f"),
    ("F16", Precision.FP16, b"\x00\x7c"),
    ("F8_E4M3", Precision.FP8, b"\x7f"),
]


@pytest.mark.parametrize(("dtype", "target", "bad"), COPY_CASES)
def test_convert_precision_refuses_nan_in_a_tensor_it_would_copy(
    tmp_path: Path, dtype: str, target: Precision, bad: bytes
) -> None:
    source = checkpoint_in(tmp_path, dtype)
    poke(source, KEY, 0, bad)
    with pytest.raises(TensorReadError, match="NaN or infinite"):
        convert_precision(
            read_header(source), tmp_path / "out.safetensors", target, protected=[source]
        )
    assert names_in_dir(tmp_path) == ["ckpt.safetensors"]


LORA_CASES = [
    ("F32", struct.pack("<f", float("nan"))),
    ("F16", b"\x00\x7c"),
    ("BF16", b"\xc0\x7f"),
    ("F8_E4M3", b"\x7f"),
]


@pytest.mark.parametrize(("dtype", "bad"), LORA_CASES)
def test_convert_lora_format_refuses_nan_in_a_tensor_it_would_copy(
    tmp_path: Path, dtype: str, bad: bytes
) -> None:
    if dtype == "F8_E4M3":
        tensors = {k: ("F8_E4M3", s) for k, s in lora_layout(28, fmt="peft").items()}
        source = write_safetensors(tmp_path / "lora.safetensors", tensors)
    else:
        source = peft_lora(tmp_path / "lora.safetensors", dtype=dtype)
    key = next(k for k in read_header(source).tensors if k.endswith("lora_A.weight"))
    poke(source, key, 0, bad)
    with pytest.raises(TensorReadError, match="NaN or infinite"):
        convert_lora_format(
            read_header(source), tmp_path / "out.safetensors", "kohya", protected=[source]
        )
    assert names_in_dir(tmp_path) == ["lora.safetensors"]


# --- item 3: F64 ----------------------------------------------------------------------------


def with_f64(source: Path, dest: Path, values: list[float]) -> Path:
    raw = struct.pack(f"<{len(values)}d", *values)

    def change(
        name: str, dtype: str, shape: tuple[int, ...], data: bytes
    ) -> tuple[str, str, tuple[int, ...], bytes]:
        return (name, "F64", shape, raw) if name == NORM else (name, dtype, shape, data)

    return rewrite(source, dest, change)


def head_values(source: Path) -> int:
    return read_header(source).tensors[NORM].shape[0]


def test_an_f64_value_too_large_for_float32_is_not_called_damaged(tmp_path: Path) -> None:
    header = one(tmp_path / "a.safetensors", "F64", struct.pack("<2d", 1.0, 1e300))
    with open_tensors(header) as reader, pytest.raises(TensorReadError) as caught:
        reader.read("a")
    assert "too large" in caught.value.problem
    assert "float32" in caught.value.problem
    assert "damaged" not in caught.value.problem


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_a_real_nan_or_inf_in_f64_still_says_damaged(tmp_path: Path, bad: float) -> None:
    header = one(tmp_path / "a.safetensors", "F64", struct.pack("<2d", 1.0, bad))
    with open_tensors(header) as reader, pytest.raises(TensorReadError) as caught:
        reader.read("a")
    assert "holds NaN or infinite values" in caught.value.problem


def test_convert_precision_names_the_tensor_with_an_f64_value_that_is_too_large(
    tmp_path: Path,
) -> None:
    base = write_checkpoint(tmp_path / "base.safetensors", blocks=28, dtype="F32", values="random")
    n = head_values(base)
    source = with_f64(base, tmp_path / "src.safetensors", [1.0] * (n - 1) + [1e300])
    with pytest.raises(PrecisionError) as caught:
        convert_precision(
            read_header(source), tmp_path / "out.safetensors", Precision.FP32, protected=[source]
        )
    assert NORM in str(caught.value)
    assert "too large" in str(caught.value)
    assert "damaged" not in str(caught.value)
    assert "out.safetensors" not in names_in_dir(tmp_path)


@pytest.mark.parametrize("target", [Precision.FP32, Precision.BF16])
def test_f64_values_lost_to_zero_when_narrowing_are_counted(
    tmp_path: Path, target: Precision
) -> None:
    base = write_checkpoint(tmp_path / "base.safetensors", blocks=28, dtype="F32", values="random")
    n = head_values(base)
    source = with_f64(base, tmp_path / "src.safetensors", [1e-50, 1e-60] + [0.5] * (n - 2))
    result = convert_precision(
        read_header(source), tmp_path / "out.safetensors", target, protected=[source]
    )
    assert len(result.warnings) == 1
    assert "rounded to zero" in result.warnings[0]
    assert "2 of" in result.warnings[0]


# --- item 4: what convert_precision accepts --------------------------------------------------


def foreign(path: Path) -> Path:
    return write_safetensors(path, {"double_blocks.0.attn.weight": ("F32", (2, 2))})


def broken_checkpoint(path: Path) -> Path:
    good = write_checkpoint(path.parent / "good.safetensors", blocks=28)
    return rewrite(good, path, lambda n, d, s, r: None if n == KEY else (n, d, s, r))


def loha(path: Path) -> Path:
    return write_safetensors(path, {"lora_unet_blocks_0_x.hada_w1_a": ("F32", (2, 2))})


def too_many_blocks(path: Path) -> Path:
    return write_lora(path, blocks=60, fmt="peft")


SOURCES = {
    "text encoder": (write_text_encoder, "text encoder"),
    "foreign": (foreign, "not an Anima"),
    "broken checkpoint": (broken_checkpoint, "layout"),
    "loha": (loha, "LoHa"),
    "too many blocks": (too_many_blocks, "block"),
}


@pytest.mark.parametrize("target", [Precision.BF16, Precision.FP8])
@pytest.mark.parametrize("name", list(SOURCES))
def test_only_an_anima_checkpoint_or_lora_is_converted(
    tmp_path: Path, name: str, target: Precision
) -> None:
    make, expected = SOURCES[name]
    source = make(tmp_path / "src.safetensors")
    before = names_in_dir(tmp_path)
    with pytest.raises(PrecisionError) as caught:
        convert_precision(
            read_header(source), tmp_path / "out.safetensors", target, protected=[source]
        )
    assert str(source) in str(caught.value)
    assert expected in str(caught.value)
    assert "limit" not in str(caught.value)
    assert names_in_dir(tmp_path) == before


def test_the_scaled_refusal_keeps_priority_over_the_scope(tmp_path: Path) -> None:
    source = write_safetensors(
        tmp_path / "s.safetensors", {"w": ("F8_E4M3", (2,)), "x.scale_weight": ("F32", ())}
    )
    with pytest.raises(ScaledFp8File, match="fp8 scaled"):
        convert_precision(
            read_header(source), tmp_path / "out.safetensors", Precision.BF16, protected=[source]
        )


def test_an_anima_lora_and_checkpoint_are_still_converted(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "l.safetensors", blocks=40, fmt="peft", values="random")
    ckpt = write_checkpoint(tmp_path / "c.safetensors", blocks=40, values="random")
    for source in (lora, ckpt):
        result = convert_precision(
            read_header(source),
            tmp_path / f"out-{source.name}",
            Precision.FP16,
            protected=[source],
        )
        assert result.path.exists()


def test_read_raw_without_memory_for_the_finite_check_is_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    header = one(tmp_path / "a.safetensors", "F32", struct.pack("<2f", 1.0, 2.0))

    def fail(*_args: object) -> object:
        raise MemoryError

    monkeypatch.setattr("torch.isfinite", fail)
    with open_tensors(header) as reader, pytest.raises(TensorReadError) as caught:
        reader.read_raw("a")
    assert "not enough memory" in caught.value.problem
