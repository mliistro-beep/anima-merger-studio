"""Write a safetensors file one tensor at a time: peak memory is about one tensor, not the model.

The caller plans the file (`PlannedTensor`: name, dtype, shape) and then hands over the tensors
one by one, in the same order. The header is built from the plan alone, so it can be written
first and the data follows without any whole-file structure. Layout, as in the reference library:
8-byte little-endian header length, UTF-8 JSON padded with spaces to a multiple of 8, then the
tensors back to back in plan order. `__metadata__` is present only when there is metadata.

The rules of the reader are not repeated here: the header bytes are validated with
`core.io.parse_header_bytes`, the very code `read_header` runs, before anything is created, so
every file planned here is accepted by `read_header`. Publishing is the job of
`core.atomic_file.write_atomic` (partial file, sync, link, cleanup on every failure).

Models are never overwritten and the source files (`protected`) are never the destination.
The exact size of the file is known from the plan, so a disk that is too small is refused at
once, before a partial file is created.

Errors: a bad plan raises `SafetensorsPlanError`; a stream that does not match the plan (missing,
extra, out of order or wrong-sized tensor) raises `TensorStreamError`; a full output disk is a
`SafeWriteError`; whatever the `tensors` iterable itself raises (a source read error) propagates
unchanged, and `core.jobs.Cancelled` is raised when `cancel()` says so.
"""

import json
import os
import shutil
import struct
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

from anima_merger.core.atomic_file import (
    SafeWriteError,
    check_destination,
    check_not_protected,
    write_atomic,
)
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import (
    DTYPE_SIZES,
    MAX_HEADER_BYTES,
    MAX_TENSORS,
    METADATA_KEY,
    SafetensorsHeaderError,
    parse_header_bytes,
    short_text,
)
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn
from anima_merger.core.messages import message

SUFFIX = ".safetensors"
_LENGTH_BYTES = 8
_ALIGNMENT = 8
# A file cannot hold more than 2**63 - 1 data bytes: the offsets are 64-bit.
_MAX_DATA_BYTES = 2**63 - 1
# memoryview format prefixes of data that is not little-endian (struct: '>' and '!' are big).
_FOREIGN_ORDER = frozenset({">", "!"})
_UNITS = ("bytes", "KiB", "MiB", "GiB", "TiB")


class SafetensorsPlanError(AnimaMergerError):
    """The planned file cannot be written; the message says what is wrong and what to do."""


class TensorStreamError(AnimaMergerError):
    """The tensors handed to the writer do not match the plan; nothing was published."""


@dataclass(frozen=True)
class PlannedTensor:
    """A tensor of the file to write: its size in bytes follows from the dtype and the shape."""

    name: str
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class _Layout:
    """The header block (length prefix, JSON, padding) and the size of the data after it."""

    header_block: bytes
    sizes: tuple[int, ...]
    data_bytes: int

    @property
    def file_bytes(self) -> int:
        return len(self.header_block) + self.data_bytes


def _human_size(size: int) -> str:
    value = float(size)
    for unit in _UNITS[:-1]:
        if value < 1024:
            return f"{value:.0f} {unit}" if unit == "bytes" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} {_UNITS[-1]}"


def _plan_error(dest: Path, problem: str, advice: str) -> SafetensorsPlanError:
    return SafetensorsPlanError(message(dest, problem, advice))


def _tensor_sizes(dest: Path, plan: Sequence[PlannedTensor]) -> tuple[int, ...]:
    """Byte size of every planned tensor, after the checks the header cannot make by itself."""
    if not plan:
        raise _plan_error(
            dest, "there are no tensors to write", "Select at least one tensor to write"
        )
    seen: set[str] = set()
    sizes = []
    for item in plan:
        if item.name == METADATA_KEY:
            raise _plan_error(
                dest,
                f"a tensor cannot be called {METADATA_KEY} (the name is reserved for metadata)",
                "Rename the tensor",
            )
        if item.name in seen:
            raise _plan_error(
                dest,
                f"the tensor name {short_text(item.name)} appears more than once",
                "Every tensor needs its own name: remove the duplicate or rename it",
            )
        seen.add(item.name)
        if item.dtype not in DTYPE_SIZES:
            raise _plan_error(
                dest,
                f"tensor {short_text(item.name)} has an unknown data type {short_text(item.dtype)}",
                f"Use one of: {', '.join(DTYPE_SIZES)}",
            )
        sizes.append(_tensor_size(dest, item))
        if sum(sizes) > _MAX_DATA_BYTES:
            raise _plan_error(
                dest,
                f"the tensors together are too big for a safetensors file (over "
                f"{_MAX_DATA_BYTES} bytes, reached at tensor {short_text(item.name)})",
                "Write fewer tensors",
            )
    return tuple(sizes)


def _tensor_size(dest: Path, item: PlannedTensor) -> int:
    """Bytes of a planned tensor; a shape that is not whole numbers or is absurd is refused."""
    dims = item.shape
    if not all(type(d) is int and 0 <= d <= _MAX_DATA_BYTES for d in dims):
        raise _plan_error(
            dest,
            f"tensor {short_text(item.name)} has an invalid shape {short_text(dims)}",
            "Every dimension must be a whole number, zero or more",
        )
    total = DTYPE_SIZES[item.dtype]
    for dim in dims if 0 not in dims else ():
        total *= dim
        if total > _MAX_DATA_BYTES:  # stop early: the product is never computed in full
            raise _plan_error(
                dest,
                f"tensor {short_text(item.name)} is too big: shape {short_text(dims)} of "
                f"{item.dtype} needs "
                f"more than {_MAX_DATA_BYTES} bytes",
                "Check the shape of the tensor",
            )
    return 0 if 0 in dims else total


def _header_json(
    plan: Sequence[PlannedTensor], sizes: Sequence[int], metadata: Mapping[str, str]
) -> bytes:
    header: dict[str, object] = {}
    if metadata:
        header[METADATA_KEY] = dict(metadata)
    begin = 0
    for item, size in zip(plan, sizes, strict=True):
        header[item.name] = {
            "dtype": item.dtype,
            "shape": list(item.shape),
            "data_offsets": [begin, begin + size],
        }
        begin += size
    # ASCII escapes keep a lone surrogate encodable, so the reader's own check rejects it.
    return json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _check_caps(dest: Path, plan: Sequence[PlannedTensor], metadata: Mapping[str, str]) -> None:
    """Refuse a plan or metadata past the reader's caps before anything is built from them."""
    if len(plan) > MAX_TENSORS:
        raise _plan_error(
            dest,
            f"the plan has {len(plan)} tensors, more than the {MAX_TENSORS} this app reads back",
            "Write fewer tensors",
        )
    characters = 0
    for key, value in metadata.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise _plan_error(
                dest,
                f"the metadata entry {short_text(key)} is not a pair of texts",
                "Metadata keys and values must be text",
            )
        characters += len(key) + len(value)
    if characters > MAX_HEADER_BYTES:
        raise _plan_error(
            dest,
            f"the metadata is too long ({characters} characters, the header may take "
            f"{MAX_HEADER_BYTES} bytes in total)",
            "Shorten or remove some metadata entries",
        )


def _build_layout(
    dest: Path,
    plan: Sequence[PlannedTensor],
    metadata: Mapping[str, str],
) -> _Layout:
    """The header block of the plan, validated with the reader's rules; nothing is written."""
    _check_caps(dest, plan, metadata)
    sizes = _tensor_sizes(dest, plan)
    raw = _header_json(plan, sizes, metadata)
    padded = raw + b" " * (-len(raw) % _ALIGNMENT)
    data_bytes = sum(sizes)
    if len(padded) > MAX_HEADER_BYTES:
        raise _plan_error(
            dest,
            f"the header would be {_human_size(len(padded))}, over the limit of "
            f"{_human_size(MAX_HEADER_BYTES)} that this app reads back",
            "Write fewer tensors or shorter names and metadata",
        )
    try:
        parse_header_bytes(dest, padded, data_bytes)
    except SafetensorsHeaderError as exc:
        raise SafetensorsPlanError(
            f"{exc}. Check the names, data types and shapes of the planned tensors"
        ) from exc
    return _Layout(struct.pack("<Q", len(padded)) + padded, tuple(sizes), data_bytes)


def planned_file_bytes(
    plan: Sequence[PlannedTensor], metadata: Mapping[str, str], dest: Path | None = None
) -> int:
    """The size of the file `write_safetensors` would write: the header block (with the
    metadata) and the tensor data. Nothing is written; the plan is validated like a write would
    (`dest` only names the file in the errors)."""
    shown = Path("output.safetensors") if dest is None else dest
    return _build_layout(shown, plan, metadata).file_bytes


def _check_free_space(dest: Path, needed: int) -> None:
    free = shutil.disk_usage(dest.parent).free
    if free < needed:
        raise SafeWriteError(
            message(
                dest,
                f"not enough free disk space: the file needs {_human_size(needed)} and the "
                f"disk has {_human_size(free)} free",
                "Free some space or choose a folder on a disk with more room",
            )
        )


def _stream_error(dest: Path, problem: str, advice: str) -> TensorStreamError:
    return TensorStreamError(message(dest, problem, advice))


_BUG_ADVICE = "This is a program error in the operation that produced the tensors; please report it"


def _next_tensor(
    dest: Path,
    stream: Iterator[tuple[str, "ReadableBuffer"]],
    plan: Sequence[PlannedTensor],
    i: int,
) -> "ReadableBuffer":
    planned = plan[i]
    try:
        name, data = next(stream)
    except StopIteration:
        raise _stream_error(
            dest,
            f"the tensors ended after {i} of {len(plan)}: {short_text(planned.name)} is missing",
            _BUG_ADVICE,
        ) from None
    if name != planned.name:
        known = any(name == other.name for other in plan)
        what = "came out of order" if known else "is not in the plan"
        raise _stream_error(
            dest,
            f"tensor {short_text(name)} {what}: {short_text(planned.name)} was expected here",
            _BUG_ADVICE,
        )
    return data


def _write_tensor(
    dest: Path, handle: BinaryIO, data: "ReadableBuffer", planned: PlannedTensor, size: int
) -> None:
    not_contiguous = _stream_error(
        dest,
        f"the data of tensor {short_text(planned.name)} is not a contiguous block of bytes",
        _BUG_ADVICE,
    )
    try:
        view = memoryview(data)
    except TypeError as exc:
        raise not_contiguous from exc
    with view:
        if not view.c_contiguous:
            raise not_contiguous
        if view.nbytes != size:
            raise _stream_error(
                dest,
                f"tensor {short_text(planned.name)} has {view.nbytes} bytes but the plan needs "
                f"{size} "
                f"({planned.dtype} {list(planned.shape)})",
                _BUG_ADVICE,
            )
        if size == 0:
            return  # an empty tensor writes nothing (and a view with a 0 in its shape cannot cast)
        if view.format[:1] in _FOREIGN_ORDER:
            raise _stream_error(
                dest,
                f"the data of tensor {short_text(planned.name)} is not in little-endian byte order "
                f"(format {short_text(view.format)})",
                "Convert the array to little-endian before handing it over",
            )
        # Contiguous, non-empty and not big-endian: the cast to bytes cannot fail.
        flat = view.cast("B")
        with flat:
            handle.write(flat)  # large buffers go straight to the file, without a copy


class _Filler:
    """The `fill` callback of `write_atomic`: header first, then the tensors one at a time."""

    def __init__(
        self,
        dest: Path,
        plan: Sequence[PlannedTensor],
        layout: _Layout,
        tensors: Iterable[tuple[str, "ReadableBuffer"]],
        progress: ProgressFn | None,
        cancel: CancelFn | None,
    ) -> None:
        self._dest = dest
        self._plan = plan
        self._layout = layout
        self._tensors = tensors
        self._progress = progress
        self._cancel = cancel

    def _check_cancel(self) -> None:
        if self._cancel is not None and self._cancel():
            raise Cancelled

    def __call__(self, handle: BinaryIO) -> None:
        handle.write(self._layout.header_block)
        handle.flush()  # the header is on disk before the first tensor is requested
        stream = iter(self._tensors)
        try:
            self._copy(handle, stream)
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()

    def _copy(self, handle: BinaryIO, stream: Iterator[tuple[str, "ReadableBuffer"]]) -> None:
        done = 0
        total = self._layout.data_bytes
        for i, planned in enumerate(self._plan):
            self._check_cancel()
            size = self._layout.sizes[i]
            # The buffer lives only in this call: the caller may free it as soon as it returns.
            data = _next_tensor(self._dest, stream, self._plan, i)
            _write_tensor(self._dest, handle, data, planned, size)
            del data
            done += size
            if self._progress is not None:
                self._progress(done, total)
        try:
            extra_name, _extra = next(stream)
        except StopIteration:
            pass
        else:
            raise _stream_error(
                self._dest,
                f"there are more tensors than planned (after {len(self._plan)}), "
                f"for example {short_text(extra_name)}",
                _BUG_ADVICE,
            )
        self._check_cancel()


def write_safetensors(
    dest: str | Path,
    plan: Sequence[PlannedTensor],
    tensors: Iterable[tuple[str, "ReadableBuffer"]],
    *,
    metadata: Mapping[str, str],
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> Path:
    """Write the planned tensors to a new `.safetensors` file and return its path.

    `tensors` yields `(name, buffer)` in plan order, lazily: each buffer is written and
    released before the next one is requested, so memory stays at about one tensor. `protected`
    lists the files that must not be the destination (the sources). The destination must not
    exist. `progress(bytes_done, bytes_total)` counts tensor data bytes and is called after each
    tensor; `cancel()` is asked before each tensor and once more before publishing.

    When a check refuses the job before it starts (destination, plan, free disk space), the
    `tensors` iterable has been neither started nor closed: the caller owns it. Metadata is
    copied as it is, control characters included; the writer does not filter it, so whoever
    displays it must escape it (what to keep in it is decided by the recipes, step M1.8).
    """
    # Sources first: a source always exists, and "it is one of the input files" is the useful
    # answer, not "the file already exists".
    check_not_protected(Path(os.path.abspath(dest)), protected)
    path = check_destination(dest, overwrite=False, suffix=SUFFIX)
    layout = _build_layout(path, plan, metadata)
    _check_free_space(path, layout.file_bytes)
    filler = _Filler(path, plan, layout, tensors, progress, cancel)
    return write_atomic(path, filler, overwrite=False)
