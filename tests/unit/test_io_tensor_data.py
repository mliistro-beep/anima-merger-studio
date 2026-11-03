"""open_tensors reads whole tensors as float32 from a safetensors file, or says why it cannot."""

import struct
from io import BufferedReader, BytesIO
from pathlib import Path

import pytest
import torch

from anima_merger.core.io import SafetensorsHeader, SafetensorsHeaderError, read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.io_tensor_data import (
    DEFAULT_MAX_TENSOR_BYTES,
    TensorReader,
    TensorReadError,
    open_tensors,
)
from tests.st_files import write_safetensors
from tests.synthetic import DEFAULT_RANK, TINY_DIMS, Dtype, LoraFormat, lora_layout, write_lora

OPEN = "anima_merger.core.io_tensor_data.open_regular"


def f32(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def one_tensor(
    path: Path, dtype: str, shape: tuple[int, ...], raw: bytes, key: str = "a"
) -> SafetensorsHeader:
    write_safetensors(path, {"pre": ("U8", (3,)), key: (dtype, shape)}, data={key: raw})
    return read_header(path)


def read_one(header: SafetensorsHeader, key: str = "a", **options: bool) -> torch.Tensor:
    with open_tensors(header) as reader:
        return reader.read(key, **options)


def fails(header: SafetensorsHeader, key: str = "a", **options: bool) -> TensorReadError:
    with pytest.raises(TensorReadError) as caught:
        read_one(header, key, **options)
    assert str(header.path) in str(caught.value)
    assert str(header.path) not in caught.value.problem
    return caught.value


def test_default_limit_is_a_named_size() -> None:
    assert DEFAULT_MAX_TENSOR_BYTES == 256 * 1024 * 1024


def _raise(error: BaseException) -> object:
    def fail(*_args: object, **_kwargs: object) -> object:
        raise error

    return fail


@pytest.mark.parametrize(
    "error",
    [
        MemoryError(),
        RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate 1 bytes"),
    ],
)
@pytest.mark.parametrize("step", ["frombuffer", "isfinite"])
def test_torch_failures_become_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException, step: str
) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (2,), f32(1, 2))
    monkeypatch.setattr(torch, step, _raise(error))
    problem = fails(header).problem
    assert "memory" in problem
    assert "DefaultCPUAllocator" not in problem
    assert isinstance(fails(header).__cause__, type(error))


def test_no_memory_for_the_raw_bytes_is_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (2,), f32(1, 2))
    # The module looks the builtin up through its globals, so a module attribute shadows it.
    monkeypatch.setattr(
        "anima_merger.core.io_tensor_data.bytearray", _raise(MemoryError()), raising=False
    )
    assert "memory" in fails(header).problem


@pytest.mark.parametrize(
    ("dtype", "raw"),
    [
        ("F32", f32(1.5, -2.0, 0.125, 3.0)),
        ("F16", b"\x00\x3e\x00\xc0\x00\x30\x00\x42"),  # 1.5 -2 0.125 3
        ("BF16", b"\xc0\x3f\x00\xc0\x00\x3e\x40\x40"),  # 1.5 -2 0.125 3
        ("F64", struct.pack("<4d", 1.5, -2.0, 0.125, 3.0)),
    ],
)
def test_each_dtype_gives_exact_float32(tmp_path: Path, dtype: str, raw: bytes) -> None:
    header = one_tensor(tmp_path / "a.safetensors", dtype, (4,), raw)
    tensor = read_one(header)
    assert tensor.dtype == torch.float32
    assert tensor.device.type == "cpu"
    assert tensor.tolist() == [1.5, -2.0, 0.125, 3.0]


@pytest.mark.parametrize("shape", [(6,), (2, 3), (1, 2, 1, 3), (3, 2)])
def test_shape_is_preserved_in_row_major_order(tmp_path: Path, shape: tuple[int, ...]) -> None:
    raw = f32(*range(6))
    tensor = read_one(one_tensor(tmp_path / "a.safetensors", "F32", shape, raw))
    assert tuple(tensor.shape) == shape
    assert tensor.is_contiguous()
    assert tensor.flatten().tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_scalar_shape(tmp_path: Path) -> None:
    tensor = read_one(one_tensor(tmp_path / "a.safetensors", "F32", (), f32(7.0)))
    assert tuple(tensor.shape) == ()
    assert tensor.item() == 7.0


@pytest.mark.parametrize("shape", [(0,), (0, 4), (3, 0)])
def test_zero_size_tensor(tmp_path: Path, shape: tuple[int, ...]) -> None:
    tensor = read_one(one_tensor(tmp_path / "a.safetensors", "BF16", shape, b""))
    assert tuple(tensor.shape) == shape
    assert tensor.dtype == torch.float32
    assert tensor.numel() == 0


def test_several_reads_in_any_order_and_repeated(tmp_path: Path) -> None:
    path = tmp_path / "a.safetensors"
    tensors = {"x": ("F32", (2,)), "y": ("F16", (2,)), "z": ("BF16", (1,))}
    data = {"x": f32(1.0, 2.0), "y": b"\x00\x3c\x00\x40", "z": b"\x80\x3f"}
    write_safetensors(path, tensors, data=data)
    with open_tensors(read_header(path)) as reader:
        z = reader.read("z")
        x = reader.read("x")
        y = reader.read("y")
        x_again = reader.read("x")
    assert (x.tolist(), y.tolist(), z.tolist()) == ([1.0, 2.0], [1.0, 2.0], [1.0])
    assert x_again.tolist() == [1.0, 2.0]


def test_the_file_is_opened_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "a.safetensors"
    write_safetensors(path, {"x": ("F32", (1,)), "y": ("F32", (1,))})
    header = read_header(path)
    calls: list[Path] = []
    from anima_merger.core.io import open_regular

    def counting(p: Path) -> tuple[BufferedReader, int]:
        calls.append(p)
        return open_regular(p)

    monkeypatch.setattr(OPEN, counting)
    with open_tensors(header) as reader:
        reader.read("x")
        reader.read("y")
    assert calls == [header.path]


def test_missing_key(tmp_path: Path) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (1,), f32(1.0))
    problem = fails(header, "nope").problem
    assert "there is no tensor 'nope'" in problem
    assert "not what it was expected to be" in problem


@pytest.mark.parametrize("dtype", ["I32", "U8", "BOOL", "F8_E8M0", "I64"])
def test_unsupported_dtype(tmp_path: Path, dtype: str) -> None:
    path = write_safetensors(tmp_path / "a.safetensors", {"a": (dtype, (2,))})
    problem = fails(read_header(path)).problem
    assert f"dtype {dtype}" in problem
    assert "not a weight dtype this app reads" in problem


def test_over_the_limit_reads_nothing(tmp_path: Path) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (4,), f32(1, 2, 3, 4))
    with open_tensors(header, max_tensor_bytes=15) as reader:
        reader._handle.close()  # a read would now fail with ValueError, not TensorReadError
        with pytest.raises(TensorReadError) as caught:
            reader.read("a")
    assert "16 bytes" in caught.value.problem
    assert "15" in caught.value.problem


def test_exactly_at_the_limit_is_allowed(tmp_path: Path) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (4,), f32(1, 2, 3, 4))
    with open_tensors(header, max_tensor_bytes=16) as reader:
        assert reader.read("a").tolist() == [1.0, 2.0, 3.0, 4.0]


def test_the_limit_must_be_positive(tmp_path: Path) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (1,), f32(1.0))
    with (
        pytest.raises(ValueError, match="max_tensor_bytes"),
        open_tensors(header, max_tensor_bytes=0),
    ):
        pass


NOT_FINITE = [
    ("F32", f32(1.0, float("nan"))),
    ("F32", f32(1.0, float("inf"))),
    ("F16", b"\x00\x3c\x00\x7c"),
    ("BF16", b"\x80\x3f\xc0\x7f"),
    ("F64", struct.pack("<2d", 1.0, float("-inf"))),
    ("F64", struct.pack("<2d", 1.0, 1e300)),  # overflows float32 to inf
]
# 1e300 is a real number in F64: it is refused too, but as "too large", not as "damaged" (see
# test_conversion_safety.py).
DAMAGED = NOT_FINITE[:-1]


@pytest.mark.parametrize(("dtype", "raw"), DAMAGED)
def test_not_finite_values_are_refused(tmp_path: Path, dtype: str, raw: bytes) -> None:
    header = one_tensor(tmp_path / "a.safetensors", dtype, (2,), raw)
    problem = fails(header).problem
    assert "NaN or infinite" in problem
    assert "damaged" in problem


@pytest.mark.parametrize(("dtype", "raw"), NOT_FINITE)
def test_not_finite_values_can_be_allowed(tmp_path: Path, dtype: str, raw: bytes) -> None:
    header = one_tensor(tmp_path / "a.safetensors", dtype, (2,), raw)
    tensor = read_one(header, require_finite=False)
    assert not bool(torch.isfinite(tensor).all())


def test_zero_size_needs_no_finite_check(tmp_path: Path) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (0,), b"")
    assert read_one(header).numel() == 0


CHANGED = (
    "the file changed while it was being read. Read the file again; if it is still being copied "
    "or downloaded, wait until that ends"
)


def changed(header: SafetensorsHeader) -> None:
    with pytest.raises(FileChanged) as caught, open_tensors(header):
        pass
    assert not isinstance(caught.value, TensorReadError)
    assert str(caught.value) == f"{str(header.path)!r}: {CHANGED}"


def test_file_cut_after_the_header_was_read(tmp_path: Path) -> None:
    path = tmp_path / "a.safetensors"
    header = one_tensor(path, "F32", (1,), f32(1.0))
    path.write_bytes(path.read_bytes()[:-2])
    changed(header)


def test_file_grown_after_the_header_was_read(tmp_path: Path) -> None:
    path = tmp_path / "a.safetensors"
    header = one_tensor(path, "F32", (1,), f32(1.0))
    path.write_bytes(path.read_bytes() + b"x")
    changed(header)


def test_file_replaced_by_another_header_of_the_same_size(tmp_path: Path) -> None:
    path = tmp_path / "a.safetensors"
    header = one_tensor(path, "F32", (1,), f32(1.0))
    raw = bytearray(path.read_bytes())
    raw[:8] = struct.pack("<Q", header.header_size + 1)
    path.write_bytes(bytes(raw))
    changed(header)


def test_a_read_that_comes_back_short_is_a_changed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.safetensors"
    header = one_tensor(path, "F32", (4,), f32(1, 2, 3, 4))
    cut = path.read_bytes()[:-4]
    monkeypatch.setattr(OPEN, lambda _: (BytesIO(cut), header.file_size))
    # The prefix still matches: only the data ends early.
    with pytest.raises(FileChanged), open_tensors(header) as reader:
        reader.read("a")


def handle_of(reader: TensorReader) -> BufferedReader:
    return reader._handle


def test_file_is_closed_after_the_block(tmp_path: Path) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (1,), f32(1.0))
    with open_tensors(header) as reader:
        handle = handle_of(reader)
        assert not handle.closed
    assert handle.closed


def test_file_is_closed_when_an_exception_escapes(tmp_path: Path) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (1,), f32(1.0))
    with pytest.raises(RuntimeError), open_tensors(header) as reader:
        handle = handle_of(reader)
        raise RuntimeError("boom")
    assert handle.closed


def test_file_is_closed_when_the_check_at_open_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.safetensors"
    header = one_tensor(path, "F32", (1,), f32(1.0))
    path.write_bytes(path.read_bytes() + b"x")
    opened: list[BytesIO] = []

    def fake(_: Path) -> tuple[BytesIO, int]:
        opened.append(BytesIO(path.read_bytes()))
        return opened[0], path.stat().st_size

    monkeypatch.setattr(OPEN, fake)
    changed(header)
    assert opened[0].closed


def test_reading_after_the_block_is_an_error(tmp_path: Path) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (1,), f32(1.0))
    with open_tensors(header) as reader:
        pass
    with pytest.raises(TensorReadError) as caught:
        reader.read("a")
    assert "already closed" in caught.value.problem


def test_the_result_does_not_depend_on_the_file_afterwards(tmp_path: Path) -> None:
    path = tmp_path / "a.safetensors"
    header = one_tensor(path, "F32", (2,), f32(1.0, 2.0))
    tensor = read_one(header)
    path.write_bytes(b"\xff" * header.file_size)
    assert tensor.tolist() == [1.0, 2.0]


def test_two_reads_of_a_key_are_independent_tensors(tmp_path: Path) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (2,), f32(1.0, 2.0))
    with open_tensors(header) as reader:
        first = reader.read("a")
        first.zero_()
        assert reader.read("a").tolist() == [1.0, 2.0]


def test_refuses_what_is_not_a_regular_file(tmp_path: Path) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (1,), f32(1.0))
    (tmp_path / "a.safetensors").unlink()
    (tmp_path / "a.safetensors").mkdir()
    with pytest.raises(SafetensorsHeaderError), open_tensors(header):
        pass


def test_missing_file_is_an_os_error(tmp_path: Path) -> None:
    header = one_tensor(tmp_path / "a.safetensors", "F32", (1,), f32(1.0))
    (tmp_path / "a.safetensors").unlink()
    with pytest.raises(OSError), open_tensors(header):  # noqa: PT011
        pass


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
@pytest.mark.parametrize("dtype", ["BF16", "F16", "F32"])
def test_a_synthetic_lora_is_read_fully(tmp_path: Path, fmt: LoraFormat, dtype: Dtype) -> None:
    path = write_lora(
        tmp_path / "l.safetensors",
        blocks=2,
        fmt=fmt,
        modules="with_adaln",
        text_encoder=fmt == "kohya",
        dtype=dtype,
        values="random",
        seed=3,
    )
    layout = lora_layout(
        2, fmt=fmt, modules="with_adaln", text_encoder=fmt == "kohya", dims=TINY_DIMS
    )
    header = read_header(path)
    weights = [k for k, shape in layout.items() if shape != ()]
    assert weights
    with open_tensors(header) as reader:
        for key in weights:
            tensor = reader.read(key)
            assert tuple(tensor.shape) == layout[key]
            assert tensor.dtype == torch.float32
            assert float(tensor.abs().max()) <= 0.25
        scalars = [k for k, shape in layout.items() if shape == ()]
        assert bool(scalars) == (fmt == "kohya")
        for key in scalars:
            assert reader.read(key).item() == float(DEFAULT_RANK)
