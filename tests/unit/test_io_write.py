"""write_safetensors: layout, round trip with our reader, and the reference library."""

import json
import math
import struct
import weakref
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from anima_merger.core.io import read_header
from anima_merger.core.io_write import PlannedTensor, write_safetensors
from tests.unit.io_write_helpers import MIXED_SPEC, nbytes, payload, plan_of, stream_of


def _write(dest: Path, plan: list[PlannedTensor], **kwargs: object) -> Path:
    options: dict[str, object] = {"metadata": {}, "protected": []}
    options.update(kwargs)
    return write_safetensors(dest, plan, stream_of(plan), **options)  # type: ignore[arg-type]


def test_round_trip_keeps_names_dtypes_shapes_offsets_and_bytes(tmp_path: Path) -> None:
    plan = plan_of(MIXED_SPEC)
    out = _write(tmp_path / "m.safetensors", plan, metadata={"format": "pt", "note": "x"})

    header = read_header(out)
    raw = out.read_bytes()[8 + header.header_size :]
    assert out == tmp_path / "m.safetensors"
    assert list(header.tensors) == [item.name for item in plan]
    assert dict(header.metadata) == {"format": "pt", "note": "x"}
    begin = 0
    for index, item in enumerate(plan):
        info = header.tensors[item.name]
        assert (info.dtype, info.shape) == (item.dtype, item.shape)
        assert info.data_offsets == (begin, begin + nbytes(item))
        assert raw[begin : begin + nbytes(item)] == payload(item, index + 1)
        begin += nbytes(item)
    assert len(raw) == begin


def test_a_returned_path_is_the_absolute_destination_and_nothing_else_is_left(
    tmp_path: Path,
) -> None:
    plan = plan_of({"a": ("U8", (2,))})
    _write(tmp_path / "m.safetensors", plan)
    assert [p.name for p in tmp_path.iterdir()] == ["m.safetensors"]


def test_without_metadata_the_header_has_no_metadata_entry(tmp_path: Path) -> None:
    out = _write(tmp_path / "m.safetensors", plan_of({"a": ("U8", (2,))}))
    raw = out.read_bytes()
    (size,) = struct.unpack("<Q", raw[:8])
    assert "__metadata__" not in json.loads(raw[8 : 8 + size])
    assert dict(read_header(out).metadata) == {}


@pytest.mark.parametrize("name", ["a", "ab", "abc", "abcdefg", "abcdefgh", "a" * 29])
def test_the_data_starts_at_a_multiple_of_eight(tmp_path: Path, name: str) -> None:
    out = _write(tmp_path / "m.safetensors", plan_of({name: ("U8", (1,))}))
    header = read_header(out)
    assert header.header_size % 8 == 0
    assert (8 + header.header_size) % 8 == 0


def test_text_outside_ascii_survives_in_names_and_metadata(tmp_path: Path) -> None:
    plan = plan_of({"blocchi.perché": ("U8", (1,))})
    out = _write(tmp_path / "m.safetensors", plan, metadata={"nota": "日本語 \U0001f642"})
    header = read_header(out)
    assert list(header.tensors) == ["blocchi.perché"]
    assert dict(header.metadata) == {"nota": "日本語 \U0001f642"}


def test_thousands_of_tensors_make_a_valid_file(tmp_path: Path) -> None:
    plan = [PlannedTensor(f"blocks.{i}.w", "U8", (i % 5,)) for i in range(3000)]
    out = _write(tmp_path / "big.safetensors", plan)
    assert len(read_header(out).tensors) == 3000


def test_the_name_may_use_a_capital_suffix_and_a_text_path(tmp_path: Path) -> None:
    out = _write(str(tmp_path / "M.SAFETENSORS"), plan_of({"a": ("U8", (1,))}))  # type: ignore[arg-type]
    assert out.name == "M.SAFETENSORS"


def test_the_reference_library_reads_the_same_names_values_and_metadata(tmp_path: Path) -> None:
    spec = {
        "z.weight": ("F32", (3, 2)),
        "a.bias": ("F16", (5,)),
        "m.scale": ("BF16", (2, 2)),
        "k.index": ("I64", (3,)),
        "b.mask": ("U8", (7,)),
    }
    dtypes = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
    dtypes.update({"I64": torch.int64, "U8": torch.uint8})
    plan = plan_of(spec)
    tensors = {
        item.name: (torch.arange(1, math.prod(item.shape) + 1) % 7)
        .reshape(item.shape)
        .to(dtypes[item.dtype])
        for item in plan
    }
    data = [
        (n, t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        for n, t in tensors.items()
    ]
    out = write_safetensors(
        tmp_path / "m.safetensors", plan, iter(data), metadata={"format": "pt"}, protected=[]
    )

    with safe_open(str(out), framework="pt") as reference:
        assert reference.metadata() == {"format": "pt"}
        assert set(reference.keys()) == set(tensors)
        for name, expected in tensors.items():
            got = reference.get_tensor(name)
            assert got.dtype == expected.dtype
            assert torch.equal(got, expected)


class _Buffer(bytearray):
    """A bytearray that can be watched with a weak reference."""


def test_the_header_is_on_disk_before_the_first_tensor_is_requested(tmp_path: Path) -> None:
    plan = plan_of({"a": ("U8", (4,))})
    seen: list[int] = []

    def stream() -> Iterator[tuple[str, bytes]]:
        (partial,) = tmp_path.iterdir()
        seen.append(partial.stat().st_size)
        yield "a", b"abcd"

    write_safetensors(tmp_path / "m.safetensors", plan, stream(), metadata={}, protected=[])
    header_block = 8 + read_header(tmp_path / "m.safetensors").header_size
    assert seen == [header_block]


def test_written_buffers_are_not_kept_by_the_writer(tmp_path: Path) -> None:
    plan = [PlannedTensor(f"t{i}", "U8", (1000,)) for i in range(4)]
    previous: list[weakref.ref[_Buffer]] = []
    alive_when_next_is_asked: list[bool] = []

    def stream() -> Iterator[tuple[str, bytearray]]:
        for item in plan:
            alive_when_next_is_asked.append(bool(previous) and previous[-1]() is not None)
            buffer = _Buffer(1000)
            previous.append(weakref.ref(buffer))
            yield item.name, buffer
            del buffer

    write_safetensors(tmp_path / "m.safetensors", plan, stream(), metadata={}, protected=[])
    assert alive_when_next_is_asked == [False] * 4
    assert all(ref() is None for ref in previous)


def test_progress_counts_data_bytes_after_each_tensor(tmp_path: Path) -> None:
    plan = plan_of({"a": ("F32", (2,)), "b": ("U8", (3,)), "c": ("F16", (0,))})
    calls: list[tuple[int, int]] = []
    _write(
        tmp_path / "m.safetensors", plan, progress=lambda done, total: calls.append((done, total))
    )
    assert calls == [(8, 11), (11, 11), (11, 11)]
