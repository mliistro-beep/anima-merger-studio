"""read_scalars reads single alpha-like values from a safetensors file, or says why it cannot."""

import struct
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest

from anima_merger.core.io import (
    SafetensorsHeader,
    SafetensorsHeaderError,
    open_regular,
    read_header,
)
from anima_merger.core.io_tensor import FileChanged, ScalarReadError, read_scalars
from tests.st_files import write_safetensors
from tests.synthetic import Dtype, encode_scalar

OPEN = "anima_merger.core.io_tensor.open_regular"
CHANGED = (
    "the file changed while it was being read. Read the file again; if it is still being copied "
    "or downloaded, wait until that ends"
)


def scalar_file(path: Path, dtype: str, raw: bytes, shape: tuple[int, ...] = ()) -> Path:
    """A file with a leading tensor and the scalar `a` (offset not zero), the scalar last."""
    tensors = {"first": ("F32", (3,)), "a": (dtype, shape), "last": ("U8", (5,))}
    return write_safetensors(path, tensors, data={"a": raw})


def read_one(header: SafetensorsHeader, key: str = "a") -> float:
    return read_scalars(header, [key])[key]


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
@pytest.mark.parametrize("value", [0.0, 2.5, -1.5, 64.0])
def test_reads_each_float_dtype(tmp_path: Path, dtype: Dtype, value: float) -> None:
    path = scalar_file(tmp_path / "a.safetensors", dtype, encode_scalar(dtype, value))
    assert read_one(read_header(path)) == value


@pytest.mark.parametrize("value", [0.0, -2.5, 0.1, 1e300])
def test_reads_f64_with_its_precision(tmp_path: Path, value: float) -> None:
    # The synthetic writers do not make F64: the bytes are packed here.
    path = scalar_file(tmp_path / "a.safetensors", "F64", struct.pack("<d", value))
    assert read_one(read_header(path)) == value


def test_reads_a_one_element_vector(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 7.0), (1,))
    assert read_one(read_header(path)) == 7.0


def test_bf16_is_the_upper_half_of_a_float32(tmp_path: Path) -> None:
    # 0x3FC0 is 1.5 in BF16; the value is read as it is stored.
    path = scalar_file(tmp_path / "a.safetensors", "BF16", b"\xc0\x3f")
    assert read_one(read_header(path)) == 1.5


def test_reads_several_scalars_with_a_single_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tensors = {f"s{i}": ("F32", ()) for i in range(5)}
    data = {f"s{i}": encode_scalar("F32", float(i)) for i in range(5)}
    path = write_safetensors(tmp_path / "a.safetensors", tensors, data=data)
    header = read_header(path)
    opened: list[Path] = []

    def counting_open(target: Path):  # type: ignore[no-untyped-def]
        opened.append(target)
        return open_regular(target)

    monkeypatch.setattr(OPEN, counting_open)
    values = read_scalars(header, ["s4", "s0", "s2", "s2"])
    assert dict(values) == {"s4": 4.0, "s0": 0.0, "s2": 2.0}
    assert len(opened) == 1


def test_no_keys_reads_nothing_and_opens_nothing(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 1.0))
    header = read_header(path)
    path.unlink()
    assert dict(read_scalars(header, [])) == {}


def test_the_result_is_read_only(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 1.0))
    with pytest.raises(TypeError):
        read_scalars(read_header(path), ["a"])["a"] = 2.0  # type: ignore[index]


def fails(path: Path, key: str = "a") -> ScalarReadError:
    with pytest.raises(ScalarReadError) as caught:
        read_one(read_header(path), key)
    assert str(caught.value).startswith(repr(str(path)) + ": ")
    assert isinstance(caught.value, SafetensorsHeaderError)
    assert str(caught.value).count(str(path)) == 1
    assert caught.value.problem in str(caught.value)
    assert str(path) not in caught.value.problem
    return caught.value


def test_missing_key(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 1.0))
    assert "no tensor 'nope'" in fails(path, "nope").problem


def test_not_a_scalar(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", bytes(8), (2,))
    problem = fails(path).problem
    assert "more than a single value" in problem
    assert "(2,)" in problem


def test_unsupported_dtype(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "I32", bytes(4))
    assert "I32" in fails(path).problem


def test_a_very_long_key_is_shortened_in_the_message(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 1.0))
    assert len(fails(path, "k" * 100_000).problem) < 300


@pytest.mark.parametrize(
    ("dtype", "raw"),
    [
        ("F32", struct.pack("<f", float("nan"))),
        ("F32", struct.pack("<f", float("inf"))),
        ("F64", struct.pack("<d", float("inf"))),
        ("F16", b"\x00\x7c"),
        ("BF16", b"\xc0\x7f"),
    ],
)
def test_not_finite(tmp_path: Path, dtype: str, raw: bytes) -> None:
    path = scalar_file(tmp_path / "a.safetensors", dtype, raw)
    assert "not a finite number" in fails(path).problem


def changed_error(header: SafetensorsHeader) -> SafetensorsHeaderError:
    with pytest.raises(FileChanged) as caught:
        read_one(header)
    assert not isinstance(caught.value, ScalarReadError)
    assert str(caught.value) == f"{str(header.path)!r}: {CHANGED}"
    return caught.value


def test_file_cut_after_the_header_was_read(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 1.0))
    header = read_header(path)
    path.write_bytes(path.read_bytes()[:-2])
    changed_error(header)


def test_file_grown_after_the_header_was_read(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 1.0))
    header = read_header(path)
    path.write_bytes(path.read_bytes() + b"x")
    changed_error(header)


def test_file_replaced_by_another_header_of_the_same_size(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 1.0))
    header = read_header(path)
    raw = bytearray(path.read_bytes())
    raw[:8] = struct.pack("<Q", header.header_size + 1)
    path.write_bytes(bytes(raw))
    changed_error(header)


def test_a_read_that_comes_back_short_is_a_changed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 1.0))
    header = read_header(path)
    cut = path.read_bytes()[: header.file_size - 3 - 5]  # ends inside the scalar
    monkeypatch.setattr(OPEN, lambda _: (BytesIO(cut), header.file_size))
    changed_error(header)


def test_refuses_what_is_not_a_regular_file(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 1.0))
    header = replace(read_header(path), path=tmp_path)
    with pytest.raises(SafetensorsHeaderError, match="not a regular file"):
        read_one(header)


def test_missing_file_is_an_os_error(tmp_path: Path) -> None:
    path = scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 1.0))
    header = read_header(path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        read_one(header)


def test_the_header_keeps_an_absolute_path_so_a_later_chdir_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scalar_file(tmp_path / "a.safetensors", "F32", encode_scalar("F32", 3.0))
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(tmp_path)
    header = read_header("a.safetensors")
    assert header.path == tmp_path / "a.safetensors"
    monkeypatch.chdir(other)
    assert read_one(header) == 3.0


def test_the_header_path_is_not_resolved_through_symlinks(tmp_path: Path) -> None:
    real = scalar_file(tmp_path / "real.safetensors", "F32", encode_scalar("F32", 1.0))
    link = tmp_path / "link.safetensors"
    link.symlink_to(real)
    assert read_header(link).path == link
