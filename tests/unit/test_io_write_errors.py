"""write_safetensors: refused plans, streams that do not match, failures, cancel, space."""

import errno
import os
import shutil
from collections import namedtuple
from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest

from anima_merger.core import atomic_file, io_write
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io_write import (
    PlannedTensor,
    SafetensorsPlanError,
    TensorStreamError,
    write_safetensors,
)
from anima_merger.core.jobs import CancelFn, Cancelled
from tests.unit.io_write_helpers import payload, plan_of, stream_of

PLAN = plan_of({"a": ("U8", (4,)), "b": ("F32", (2,)), "c": ("U8", (3,))})
_Usage = namedtuple("_Usage", "total used free")  # noqa: PYI024


def _go(
    dest: Path,
    plan: list[PlannedTensor],
    tensors: Iterable[tuple[str, object]] | None = None,
    **kwargs: object,
) -> Path:
    options: dict[str, object] = {"metadata": {}, "protected": []}
    options.update(kwargs)
    stream = stream_of(plan) if tensors is None else tensors
    return write_safetensors(dest, plan, stream, **options)  # type: ignore[arg-type]


def _empty(folder: Path) -> bool:
    return not list(folder.iterdir())


@pytest.mark.parametrize(
    ("plan", "metadata", "text"),
    [
        ([], {}, "no tensors"),
        (plan_of({"a": ("U8", (1,))}) * 2, {}, "'a' appears more than once"),
        (plan_of({"__metadata__": ("U8", (1,))}), {}, "reserved"),
        (plan_of({"a": ("F33", (1,))}), {}, "unknown data type 'F33'"),
        (plan_of({"a": ("U8", (-1,))}), {}, "invalid shape"),
        (plan_of({"a": ("U8", (1,) * 9)}), {}, "rank 9"),
        (plan_of({"": ("U8", (1,))}), {}, "name is empty"),
        (plan_of({"a‮b": ("U8", (1,))}), {}, "unsafe character"),
        (plan_of({"a": ("U8", (1,))}), {"k": "\ud800"}, "lone surrogate"),
        (plan_of({"a": ("U8", (1,))}), {"k": 3}, "not a pair of texts"),
        (plan_of({"a": ("U8", (1,))}), {1: "x"}, "not a pair of texts"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_a_bad_plan_is_refused_before_anything_is_created(
    tmp_path: Path, plan: list[PlannedTensor], metadata: dict[str, str], text: str
) -> None:
    consumed: list[int] = []

    def stream() -> Iterator[tuple[str, bytes]]:
        consumed.append(1)
        yield from ()

    with pytest.raises(SafetensorsPlanError, match=text) as caught:
        _go(tmp_path / "m.safetensors", plan, stream(), metadata=metadata)
    assert isinstance(caught.value, AnimaMergerError)
    assert str(tmp_path / "m.safetensors") in str(caught.value)
    assert _empty(tmp_path)
    assert consumed == []


def test_a_header_over_the_reader_limit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(io_write, "MAX_HEADER_BYTES", 64)
    with pytest.raises(SafetensorsPlanError, match="over the limit"):
        _go(tmp_path / "m.safetensors", PLAN)
    assert _empty(tmp_path)


@pytest.mark.parametrize("bad_name", ["m.ckpt", "m", "m.safetensors.bak"])
def test_the_suffix_must_be_safetensors(tmp_path: Path, bad_name: str) -> None:
    with pytest.raises(SafeWriteError, match=r"\.safetensors"):
        _go(tmp_path / bad_name, PLAN)
    assert _empty(tmp_path)


def test_an_existing_destination_is_refused_and_left_as_it_was(tmp_path: Path) -> None:
    dest = tmp_path / "m.safetensors"
    dest.write_bytes(b"precious")
    with pytest.raises(SafeWriteError, match="already exists.*another name"):
        _go(dest, PLAN)
    assert dest.read_bytes() == b"precious"
    assert [p.name for p in tmp_path.iterdir()] == ["m.safetensors"]


def test_a_protected_file_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "src.safetensors"
    source.write_bytes(b"source")
    with pytest.raises(SafeWriteError, match="never overwritten"):
        _go(source, PLAN, protected=[source])
    assert source.read_bytes() == b"source"


def test_a_protected_file_is_refused_through_links(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    source = real / "src.safetensors"
    source.write_bytes(b"source")
    (tmp_path / "folder_link").symlink_to(real, target_is_directory=True)
    (tmp_path / "file_link.safetensors").symlink_to(source)
    for dest in (tmp_path / "folder_link" / "src.safetensors", tmp_path / "file_link.safetensors"):
        with pytest.raises(SafeWriteError, match="never overwritten"):
            _go(dest, PLAN, protected=[source])
    assert source.read_bytes() == b"source"


def test_a_missing_tensor_stops_the_job(tmp_path: Path) -> None:
    with pytest.raises(TensorStreamError, match=r"ended after 2 of 3.*'c' is missing"):
        _go(tmp_path / "m.safetensors", PLAN, list(stream_of(PLAN))[:2])
    assert _empty(tmp_path)


def test_a_stream_with_no_tensors_at_all_is_a_missing_tensor(tmp_path: Path) -> None:
    with pytest.raises(TensorStreamError, match=r"ended after 0 of 3.*'a' is missing"):
        _go(tmp_path / "m.safetensors", PLAN, [])
    assert _empty(tmp_path)


def test_an_extra_tensor_is_detected_after_the_last_planned_one(tmp_path: Path) -> None:
    extra = [*stream_of(PLAN), ("zz", b"1")]
    with pytest.raises(TensorStreamError, match=r"more tensors than planned.*'zz'"):
        _go(tmp_path / "m.safetensors", PLAN, extra)
    assert _empty(tmp_path)


def test_tensors_out_of_order_are_refused(tmp_path: Path) -> None:
    items = list(stream_of(PLAN))
    items[0], items[1] = items[1], items[0]
    with pytest.raises(TensorStreamError, match=r"'b' came out of order.*'a' was expected"):
        _go(tmp_path / "m.safetensors", PLAN, items)
    assert _empty(tmp_path)


def test_a_tensor_that_is_not_in_the_plan_is_refused(tmp_path: Path) -> None:
    items = list(stream_of(PLAN))
    items[1] = ("other", items[1][1])
    with pytest.raises(TensorStreamError, match="'other' is not in the plan"):
        _go(tmp_path / "m.safetensors", PLAN, items)
    assert _empty(tmp_path)


@pytest.mark.parametrize("length", [0, 7, 9])
def test_a_tensor_of_the_wrong_length_is_refused(tmp_path: Path, length: int) -> None:
    items = list(stream_of(PLAN))
    items[1] = ("b", bytes(length))
    with pytest.raises(TensorStreamError, match=rf"'b' has {length} bytes.*needs 8"):
        _go(tmp_path / "m.safetensors", PLAN, items)
    assert _empty(tmp_path)


@pytest.mark.parametrize("bad", ["text", memoryview(bytes(8))[::2], 12])
def test_data_that_is_not_a_contiguous_buffer_is_refused(tmp_path: Path, bad: object) -> None:
    items = [("a", payload(PLAN[0])), ("b", bad), ("c", payload(PLAN[2]))]
    with pytest.raises(TensorStreamError, match="not a contiguous block of bytes"):
        _go(tmp_path / "m.safetensors", PLAN, items)
    assert _empty(tmp_path)


def test_a_multidimensional_buffer_is_written_as_flat_bytes(tmp_path: Path) -> None:
    plan = plan_of({"a": ("U8", (2, 3))})
    two_d = memoryview(bytes(range(6))).cast("B", (2, 3))
    out = _go(tmp_path / "m.safetensors", plan, [("a", two_d)])
    assert out.read_bytes().endswith(bytes(range(6)))


def test_an_error_of_the_source_passes_through_unchanged(tmp_path: Path) -> None:
    failure = OSError(errno.EIO, "read failed")

    def stream() -> Iterator[tuple[str, bytes]]:
        yield "a", payload(PLAN[0])
        raise failure

    with pytest.raises(OSError, match="read failed") as caught:
        _go(tmp_path / "m.safetensors", PLAN, stream())
    assert caught.value is failure
    assert _empty(tmp_path)


def test_the_generator_is_closed_when_the_job_fails(tmp_path: Path) -> None:
    closed: list[bool] = []

    def stream() -> Iterator[tuple[str, bytes]]:
        try:
            yield "a", payload(PLAN[0])
            yield "b", b"short"
        finally:
            closed.append(True)

    with pytest.raises(TensorStreamError):
        _go(tmp_path / "m.safetensors", PLAN, stream())
    assert closed == [True]


def test_a_full_disk_is_a_plain_write_error_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_self: object, _data: object) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(atomic_file._RawFile, "write", refuse)
    with pytest.raises(SafeWriteError, match="No space left on device"):
        _go(tmp_path / "m.safetensors", PLAN)
    assert _empty(tmp_path)


def test_a_full_disk_in_the_middle_of_the_data_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_write = atomic_file._RawFile.write
    calls: list[int] = []

    def fail_second(self: atomic_file._RawFile, data: object) -> int:
        calls.append(1)
        if len(calls) > 1:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(self, data)  # type: ignore[arg-type]

    monkeypatch.setattr(atomic_file._RawFile, "write", fail_second)
    plan = [PlannedTensor("big", "U8", (3 * 1024 * 1024,))]
    with pytest.raises(SafeWriteError, match="No space left"):
        _go(tmp_path / "m.safetensors", plan, [("big", bytes(3 * 1024 * 1024))])
    assert _empty(tmp_path)


def _cancel_on(call_number: int, calls: list[int]) -> CancelFn:
    def cancel() -> bool:
        calls.append(1)
        return len(calls) == call_number

    return cancel


@pytest.mark.parametrize(
    ("call_number", "tensors_read"),
    [(1, 0), (2, 1), (3, 2), (4, 3)],
    ids=["first", "middle", "late", "publish"],
)
def test_cancel_is_asked_before_each_tensor_and_before_publishing(
    tmp_path: Path, call_number: int, tensors_read: int
) -> None:
    produced: list[str] = []

    def stream() -> Iterator[tuple[str, bytes]]:
        for name, data in stream_of(PLAN):
            produced.append(name)
            yield name, data

    calls: list[int] = []
    with pytest.raises(Cancelled):
        _go(tmp_path / "m.safetensors", PLAN, stream(), cancel=_cancel_on(call_number, calls))
    assert len(produced) == tensors_read
    assert len(calls) == call_number
    assert _empty(tmp_path)


def test_without_a_cancel_request_the_file_is_published(tmp_path: Path) -> None:
    calls: list[int] = []
    out = _go(tmp_path / "m.safetensors", PLAN, cancel=_cancel_on(99, calls))
    assert out.exists()
    assert len(calls) == 4


def _free(monkeypatch: pytest.MonkeyPatch, free: int) -> list[Path]:
    asked: list[Path] = []

    def fake(path: str | os.PathLike[str]) -> _Usage:
        asked.append(Path(path))
        return _Usage(10**12, 10**12 - free, free)

    monkeypatch.setattr(shutil, "disk_usage", fake)
    return asked


def test_not_enough_space_is_refused_at_once_with_both_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _free(monkeypatch, 10)
    consumed: list[int] = []

    def stream() -> Iterator[tuple[str, bytes]]:
        consumed.append(1)
        yield from stream_of(PLAN)

    with pytest.raises(SafeWriteError, match=r"not enough free disk space.*needs .*10 bytes free"):
        _go(tmp_path / "m.safetensors", PLAN, stream())
    assert asked == [tmp_path]
    assert _empty(tmp_path)
    assert consumed == []


def test_the_exact_file_size_is_enough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _go(tmp_path / "ref.safetensors", PLAN)
    size = out.stat().st_size
    out.unlink()

    _free(monkeypatch, size - 1)
    with pytest.raises(SafeWriteError, match="not enough free disk space"):
        _go(out, PLAN)
    _free(monkeypatch, size)
    assert _go(out, PLAN).stat().st_size == size


@pytest.mark.parametrize(
    ("elements", "text"),
    [
        (1500, "1.5 KiB"),
        (3 * 1024**2, "3.0 MiB"),
        (5 * 1024**3, "5.0 GiB"),
        (2 * 1024**4, "2.0 TiB"),
    ],
)
def test_the_needed_size_is_shown_in_readable_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, elements: int, text: str
) -> None:
    _free(monkeypatch, 10)
    plan = [PlannedTensor("a", "U8", (elements,))]
    with pytest.raises(SafeWriteError, match=rf"needs .*{text}"):
        _go(tmp_path / "m.safetensors", plan, [])
    assert _empty(tmp_path)
