"""write_safetensors: typed buffers, byte order, empty tensors, bounds and the buffer lifetime."""

import array
import os
import weakref
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from anima_merger.core import io_write
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import read_header
from anima_merger.core.io_write import (
    PlannedTensor,
    SafetensorsPlanError,
    TensorStreamError,
    write_safetensors,
)


def _one(tmp_path: Path, item: PlannedTensor, data: object) -> Path:
    return write_safetensors(
        tmp_path / "m.safetensors",
        [item],
        iter([(item.name, data)]),  # type: ignore[arg-type]
        metadata={},
        protected=[],
    )


def _data(out: Path) -> bytes:
    return out.read_bytes()[8 + read_header(out).header_size :]


def test_a_buffer_with_zero_elements_and_several_dimensions_writes_nothing(tmp_path: Path) -> None:
    item = PlannedTensor("a", "F32", (0, 4))
    out = _one(tmp_path, item, np.zeros((0, 4), dtype=np.float32))
    assert read_header(out).tensors["a"].shape == (0, 4)
    assert _data(out) == b""


def test_a_big_endian_buffer_is_refused_instead_of_written_as_is(tmp_path: Path) -> None:
    item = PlannedTensor("a", "F32", (2,))
    with pytest.raises(TensorStreamError, match="byte order"):
        _one(tmp_path, item, np.array([1.0, 2.0], dtype=">f4"))
    assert list(tmp_path.iterdir()) == []


def test_a_little_endian_array_and_raw_bytes_are_accepted(tmp_path: Path) -> None:
    item = PlannedTensor("a", "F32", (2,))
    values = np.array([1.0, 2.0], dtype="<f4")
    assert _data(_one(tmp_path, item, values)) == values.tobytes()
    other = tmp_path / "raw"
    other.mkdir()
    assert _data(_one(other, item, memoryview(values.tobytes()))) == values.tobytes()


@pytest.mark.parametrize(
    ("dtype", "make"),
    [
        ("F32", lambda: array.array("f", [1.0, 2.5, -3.0])),
        ("F32", lambda: np.array([1.0, 2.5, -3.0], dtype=np.float32)),
        ("F16", lambda: np.array([1.0, 2.5, -3.0], dtype=np.float16)),
        ("I64", lambda: np.array([1, 2, 3], dtype=np.int64)),
    ],
    ids=["array-f", "numpy-f32", "numpy-f16", "numpy-i64"],
)
def test_typed_buffers_are_measured_in_bytes_not_in_elements(
    tmp_path: Path, dtype: str, make: object
) -> None:
    buffer = make()  # type: ignore[operator]
    out = _one(tmp_path, PlannedTensor("a", dtype, (3,)), buffer)
    assert _data(out) == memoryview(buffer).tobytes()


@pytest.mark.parametrize(
    "make",
    [
        lambda: array.array("f", [1.0, 2.0]),
        lambda: np.zeros(2, dtype=np.float32),
        lambda: np.zeros(5, dtype=np.float16),
    ],
    ids=["array-f", "numpy-f32", "numpy-f16"],
)
def test_a_typed_buffer_of_the_wrong_byte_length_is_refused(tmp_path: Path, make: object) -> None:
    with pytest.raises(TensorStreamError, match="needs 12"):
        _one(tmp_path, PlannedTensor("a", "F32", (3,)), make())  # type: ignore[operator]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "shape",
    [(2**40, 2**40), (2**70,), (2**63,), (2**62, 4), (-1,), (1.5,), (True,)],
)
def test_an_absurd_shape_gets_a_plain_plan_error(tmp_path: Path, shape: tuple[int, ...]) -> None:
    with pytest.raises(SafetensorsPlanError, match=r"'a'.*(invalid shape|too big)") as caught:
        write_safetensors(
            tmp_path / "m.safetensors",
            [PlannedTensor("a", "U8", shape)],
            iter([]),
            metadata={},
            protected=[],
        )
    assert "literal" not in str(caught.value)
    assert list(tmp_path.iterdir()) == []


def test_sizes_that_only_add_up_to_too_much_are_refused(tmp_path: Path) -> None:
    plan = [PlannedTensor(f"t{i}", "U8", (2**62,)) for i in range(3)]
    with pytest.raises(SafetensorsPlanError, match="too big"):
        write_safetensors(tmp_path / "m.safetensors", plan, iter([]), metadata={}, protected=[])


def _no_header(*_a: object) -> bytes:
    raise AssertionError("the header was built before the caps were checked")


def test_too_many_tensors_are_refused_before_anything_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(io_write, "MAX_TENSORS", 3)
    monkeypatch.setattr(io_write, "_header_json", _no_header)
    plan = [PlannedTensor(f"t{i}", "U8", (1,)) for i in range(4)]
    with pytest.raises(SafetensorsPlanError, match="4 tensors"):
        write_safetensors(tmp_path / "m.safetensors", plan, iter([]), metadata={}, protected=[])


def test_huge_metadata_is_refused_before_anything_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(io_write, "MAX_HEADER_BYTES", 64)
    monkeypatch.setattr(io_write, "_header_json", _no_header)
    with pytest.raises(SafetensorsPlanError, match="metadata"):
        write_safetensors(
            tmp_path / "m.safetensors",
            [PlannedTensor("a", "U8", (1,))],
            iter([]),
            metadata={"k": "x" * 100},
            protected=[],
        )


class _Buffer(bytearray):
    """A bytearray that can be watched with a weak reference."""


def test_the_last_buffer_is_freed_before_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = [PlannedTensor(f"t{i}", "U8", (1000,)) for i in range(3)]
    refs: list[weakref.ref[_Buffer]] = []
    alive_at_sync: list[bool] = []

    def make() -> _Buffer:
        buffer = _Buffer(1000)
        refs.append(weakref.ref(buffer))
        return buffer

    def stream() -> Iterator[tuple[str, _Buffer]]:
        for item in plan:
            yield item.name, make()

    real_fsync = os.fsync

    def spy(fd: int) -> None:
        alive_at_sync.append(any(ref() is not None for ref in refs))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy)
    write_safetensors(tmp_path / "m.safetensors", plan, stream(), metadata={}, protected=[])
    assert len(refs) == 3
    assert alive_at_sync[0] is False


def test_a_refusal_before_starting_leaves_the_iterable_untouched(tmp_path: Path) -> None:
    started: list[bool] = []

    def stream() -> Iterator[tuple[str, bytes]]:
        started.append(True)
        yield from ()

    generator = stream()
    with pytest.raises(SafeWriteError):
        write_safetensors(
            tmp_path / "m.bad",
            [PlannedTensor("a", "U8", (1,))],
            generator,
            metadata={},
            protected=[],
        )
    assert started == []
    assert next(generator, None) is None  # still usable by the caller (it was not closed)
    assert started == [True]
