"""M1.4 part A: fp8 weights, raw reads, and the refusal of ComfyUI "fp8 scaled" files."""

import struct
from io import BytesIO
from pathlib import Path

import pytest
import torch

from anima_merger.core.io import SafetensorsHeader, ScaledFp8File, is_scaled_fp8, read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.io_tensor_data import (
    TensorReadError,
    open_tensors,
)
from tests.st_files import write_safetensors

E4M3_ONE, E4M3_MINUS_ONE, E4M3_MAX, E4M3_NAN = 0x38, 0xB8, 0x7E, 0x7F
E5M2_ONE, E5M2_MINUS_ONE, E5M2_MAX, E5M2_INF, E5M2_NAN = 0x3C, 0xBC, 0x7B, 0x7C, 0x7E


def one(path: Path, dtype: str, shape: tuple[int, ...], raw: bytes) -> SafetensorsHeader:
    write_safetensors(path, {"pre": ("U8", (3,)), "a": (dtype, shape)}, data={"a": raw})
    return read_header(path)


def read_a(header: SafetensorsHeader, **options: bool) -> torch.Tensor:
    with open_tensors(header) as reader:
        return reader.read("a", **options)


# --- fp8 weights ------------------------------------------------------------------------


def test_e4m3_values_are_read_as_float32(tmp_path: Path) -> None:
    raw = bytes([E4M3_ONE, 0x00, E4M3_MINUS_ONE, E4M3_MAX])
    tensor = read_a(one(tmp_path / "a.safetensors", "F8_E4M3", (4,), raw))
    assert tensor.dtype == torch.float32
    assert tensor.tolist() == [1.0, 0.0, -1.0, 448.0]


def test_e5m2_values_are_read_as_float32(tmp_path: Path) -> None:
    raw = bytes([E5M2_ONE, 0x00, E5M2_MINUS_ONE, E5M2_MAX])
    tensor = read_a(one(tmp_path / "a.safetensors", "F8_E5M2", (2, 2), raw))
    assert tuple(tensor.shape) == (2, 2)
    assert tensor.flatten().tolist() == [1.0, 0.0, -1.0, 57344.0]


def test_the_e4m3_nan_byte_is_refused_by_the_finite_check(tmp_path: Path) -> None:
    header = one(tmp_path / "a.safetensors", "F8_E4M3", (2,), bytes([E4M3_ONE, E4M3_NAN]))
    with pytest.raises(TensorReadError, match="NaN or infinite"):
        read_a(header)
    assert torch.isnan(read_a(header, require_finite=False)[1])


@pytest.mark.parametrize("byte", [E5M2_INF, E5M2_NAN])
def test_the_e5m2_infinity_and_nan_bytes_are_refused(tmp_path: Path, byte: int) -> None:
    header = one(tmp_path / "a.safetensors", "F8_E5M2", (2,), bytes([E5M2_ONE, byte]))
    with pytest.raises(TensorReadError, match="NaN or infinite"):
        read_a(header)
    assert not torch.isfinite(read_a(header, require_finite=False)[1])


def test_the_dtype_message_lists_the_dtypes_that_are_read(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"a": ("I32", (2,))})
    with pytest.raises(TensorReadError) as caught:
        read_a(read_header(path))
    assert "F8_E4M3" in caught.value.problem
    assert "F8_E5M2" in caught.value.problem
    assert "not a weight dtype this app reads" in caught.value.problem


# --- raw reads --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "shape", "raw"),
    [
        ("F32", (2,), struct.pack("<2f", 1.5, -2.0)),
        ("BF16", (2,), b"\xc0\x3f\x00\xc0"),
        ("F8_E4M3", (3,), bytes([E4M3_ONE, 0x01, 0x80])),
        ("I32", (2,), struct.pack("<2i", -5, 7)),
        ("BOOL", (3,), b"\x01\x00\x01"),
        ("F8_E8M0", (2,), b"\x7f\x80"),
    ],
)
def test_read_raw_gives_the_stored_bytes_without_conversion(
    tmp_path: Path, dtype: str, shape: tuple[int, ...], raw: bytes
) -> None:
    header = one(tmp_path / "a.safetensors", dtype, shape, raw)
    with open_tensors(header) as reader:
        got = reader.read_raw("a")
    assert isinstance(got, bytes)
    assert got == raw


def test_read_raw_does_not_check_for_nan_when_asked_not_to(tmp_path: Path) -> None:
    raw = struct.pack("<2f", float("nan"), float("inf"))
    header = one(tmp_path / "a.safetensors", "F32", (2,), raw)
    with open_tensors(header) as reader:
        assert reader.read_raw("a", require_finite=False) == raw


def test_read_raw_of_an_empty_tensor_is_empty(tmp_path: Path) -> None:
    header = one(tmp_path / "a.safetensors", "BF16", (0, 4), b"")
    with open_tensors(header) as reader:
        assert reader.read_raw("a") == b""


def test_read_raw_of_the_first_tensor_does_not_read_its_neighbour(tmp_path: Path) -> None:
    header = one(tmp_path / "a.safetensors", "U8", (2,), b"\x09\x08")
    with open_tensors(header) as reader:
        assert reader.read_raw("pre") == b"\x00\x00\x00"
        assert reader.read_raw("a") == b"\x09\x08"


def test_read_raw_of_a_missing_tensor(tmp_path: Path) -> None:
    header = one(tmp_path / "a.safetensors", "U8", (1,), b"\x01")
    with open_tensors(header) as reader, pytest.raises(TensorReadError) as caught:
        reader.read_raw("nope")
    assert "there is no tensor 'nope'" in caught.value.problem
    assert str(header.path) in str(caught.value)


def test_read_raw_after_the_file_was_closed(tmp_path: Path) -> None:
    header = one(tmp_path / "a.safetensors", "U8", (1,), b"\x01")
    with open_tensors(header) as reader:
        pass
    with pytest.raises(TensorReadError, match="already closed"):
        reader.read_raw("a")


def test_read_raw_respects_the_size_limit_before_reading(tmp_path: Path) -> None:
    header = one(tmp_path / "a.safetensors", "F32", (4,), bytes(16))
    with open_tensors(header, max_tensor_bytes=15) as reader:
        reader._handle.close()  # a read would now fail with ValueError, not TensorReadError
        with pytest.raises(TensorReadError) as caught:
            reader.read_raw("a")
    assert "16 bytes" in caught.value.problem
    with open_tensors(header, max_tensor_bytes=16) as reader:
        assert reader.read_raw("a") == bytes(16)


def test_read_raw_of_a_file_that_ended_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.safetensors"
    header = one(path, "U8", (4,), b"\x01\x02\x03\x04")
    cut = path.read_bytes()[:-2]
    monkeypatch.setattr(
        "anima_merger.core.io_tensor_data.open_regular", lambda _: (BytesIO(cut), header.file_size)
    )
    with open_tensors(header) as reader, pytest.raises(FileChanged):
        reader.read_raw("a")


class _NoMemoryHandle:
    def seek(self, _offset: int) -> int:
        return 0

    def read(self, _size: int) -> bytes:
        raise MemoryError


def test_read_raw_without_memory_is_a_typed_error(tmp_path: Path) -> None:
    header = one(tmp_path / "a.safetensors", "U8", (1,), b"\x01")
    with open_tensors(header) as reader:
        reader._handle = _NoMemoryHandle()  # type: ignore[assignment]
        with pytest.raises(TensorReadError) as caught:
            reader.read_raw("a")
    assert "not enough memory" in caught.value.problem
    assert isinstance(caught.value.__cause__, MemoryError)


# --- ComfyUI "fp8 scaled" files ------------------------------------------------------------


def scaled_header(path: Path, extra: str) -> SafetensorsHeader:
    write_safetensors(path, {"w": ("F8_E4M3", (2,)), extra: ("F32", (1,))})
    return read_header(path)


@pytest.mark.parametrize(
    "key",
    [
        "scaled_fp8",
        "model.diffusion_model.scaled_fp8",
        "net.blocks.0.mlp.layer1.scale_weight",
        "net.blocks.0.mlp.layer1.scale_weight".replace("net.", ""),
    ],
)
def test_a_scaled_fp8_file_is_detected(tmp_path: Path, key: str) -> None:
    assert is_scaled_fp8(scaled_header(tmp_path / "a.safetensors", key))


@pytest.mark.parametrize("key", ["scaled_fp8_extra", "my_scale_weight", "x.scale_weights", "w2"])
def test_other_names_are_not_taken_for_a_scaled_file(tmp_path: Path, key: str) -> None:
    assert not is_scaled_fp8(scaled_header(tmp_path / "a.safetensors", key))


def test_open_tensors_refuses_a_scaled_fp8_file_with_what_to_do(tmp_path: Path) -> None:
    header = scaled_header(tmp_path / "a.safetensors", "net.x.scale_weight")
    with pytest.raises(ScaledFp8File) as caught, open_tensors(header):
        pass
    text = str(caught.value)
    assert str(header.path) in text
    assert "scale" in text
    assert "wrong" in text
    assert "unscaled" in text  # what to do


def test_an_ordinary_fp8_file_is_still_opened(tmp_path: Path) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"w": ("F8_E4M3", (2,))})
    with open_tensors(read_header(path)) as reader:
        assert reader.read("w").tolist() == [0.0, 0.0]
