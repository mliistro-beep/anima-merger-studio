"""Safetensors header reader: pure Python, never touches the tensor data.

Files come from untrusted sources, so the header is validated strictly and every failure is a
`SafetensorsHeaderError` that names the file (escaped with repr) and the problem. Values echoed
from the file in messages are shortened, so a message is always small. Layout of the format: an
8-byte little-endian unsigned length N, N bytes of UTF-8 JSON object, then the data buffer.

Tensor names are restricted to printable text (`str.isprintable`): empty names and names with
control, format (bidi overrides, zero-width), surrogate, private-use, unassigned or separator
characters (any whitespace except the plain space) are rejected.
Metadata keys and values are free text (model descriptions) and are only checked for lone
surrogates; whatever shows them (the UI) must escape them when rendering.
"""

import json
import os
import stat
import struct
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from io import BufferedReader
from pathlib import Path
from types import MappingProxyType
from typing import Any

from anima_merger.core.errors import AnimaMergerError

# About 30x the largest header of the real Anima files (539 KB); parsing a header at the cap
# can take several hundred MB for a moment, so the cap stays well below the 100 MiB of the
# reference library.
MAX_HEADER_BYTES = 16 * 1024 * 1024

# Generous limits compared with the real files (rank 2, 1428 tensors).
MAX_RANK = 8
MAX_TENSORS = 200_000
_MAX_DIMENSION = 2**63 - 1
# 2**63 has 19 digits: longer integer literals are never valid and are costly to convert.
_MAX_INT_CHARS = 20
_MAX_FLOAT_CHARS = 32

_MAX_SHOWN_CHARS = 80
_MAX_SHOWN_ITEMS = 4
# Every tensor entry is an object, plus the top level and __metadata__.
_MAX_OBJECTS = MAX_TENSORS + 2
METADATA_KEY = "__metadata__"
_LENGTH_BYTES = 8
_ENTRY_KEYS = frozenset({"dtype", "shape", "data_offsets"})

DTYPE_SIZES: Mapping[str, int] = MappingProxyType(
    {
        "BOOL": 1,
        "U8": 1,
        "I8": 1,
        "F8_E5M2": 1,
        "F8_E4M3": 1,
        "F8_E8M0": 1,
        "I16": 2,
        "U16": 2,
        "F16": 2,
        "BF16": 2,
        "I32": 4,
        "U32": 4,
        "F32": 4,
        "F64": 8,
        "I64": 8,
        "U64": 8,
    }
)


class SafetensorsHeaderError(AnimaMergerError):
    """The file is not a valid safetensors file (the message names the file and the problem).

    `own_advice` is True for the subclasses whose message already says what to do (a file that
    changed, a tensor that cannot be read): the command line then adds no generic hint.
    """

    own_advice: bool = False


@dataclass(frozen=True)
class TensorInfo:
    """One tensor entry of the header; offsets are relative to the start of the data buffer."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]

    @property
    def nbytes(self) -> int:
        begin, end = self.data_offsets
        return end - begin


@dataclass(frozen=True)
class SafetensorsHeader:
    """A parsed and validated header; tensors keep the order of the file."""

    path: Path
    header_size: int
    file_size: int
    tensors: Mapping[str, TensorInfo]
    metadata: Mapping[str, str]


def read_header(
    path: str | os.PathLike[str], *, max_header_bytes: int = MAX_HEADER_BYTES
) -> SafetensorsHeader:
    """Read and validate the header of a safetensors file without reading tensor data.

    The path is made absolute (not resolved) so that a later change of the working directory
    cannot point the header at another file. Symbolic links are followed. Anything that is not
    a regular file (a directory, a FIFO, a device) raises SafetensorsHeaderError without
    blocking, and so does a path with a NUL byte.
    OSError from opening the file (missing file, no permission) propagates unchanged. Metadata
    is returned as it is in the file: escape it before showing it.
    """
    file_path = Path(path).absolute()
    handle, file_size = open_regular(file_path)
    with handle:
        if file_size < _LENGTH_BYTES:
            raise _error(file_path, f"file is shorter than {_LENGTH_BYTES} bytes")
        prefix = handle.read(_LENGTH_BYTES)
        if len(prefix) != _LENGTH_BYTES:
            raise _error(file_path, "file changed while reading (the length is truncated)")
        (header_size,) = struct.unpack("<Q", prefix)
        if header_size == 0:
            raise _error(file_path, "header size is 0")
        if header_size > max_header_bytes:
            raise _error(
                file_path,
                f"header size {header_size} exceeds the limit of {max_header_bytes} bytes",
            )
        if _LENGTH_BYTES + header_size > file_size:
            raise _error(
                file_path,
                f"header size {header_size} goes past the end of the file ({file_size} bytes)",
            )
        raw = handle.read(header_size)
        if len(raw) != header_size:
            raise _error(
                file_path,
                f"file changed while reading: expected {header_size} header bytes, read {len(raw)}",
            )

    buffer_size = file_size - _LENGTH_BYTES - header_size
    tensors, metadata = parse_header_bytes(file_path, raw, buffer_size)
    return SafetensorsHeader(
        path=file_path,
        header_size=header_size,
        file_size=file_size,
        tensors=MappingProxyType(tensors),
        metadata=MappingProxyType(metadata),
    )


def parse_header_bytes(
    path: Path, raw: bytes, buffer_size: int
) -> tuple[dict[str, TensorInfo], dict[str, str]]:
    """Validate the JSON bytes of a header against a data buffer of `buffer_size` bytes.

    The same rules as `read_header` (it calls this), usable on a header that has not been
    written yet: the writer checks what it plans with the rules of the reader. `path` only names
    the file in the error messages. Returns the tensors in header order and the metadata.
    """
    parsed = _parse_json(path, raw)
    metadata = _parse_metadata(path, parsed.pop(METADATA_KEY, None))
    if len(parsed) > MAX_TENSORS:
        raise _error(path, f"too many tensors ({len(parsed)}, the limit is {MAX_TENSORS})")
    tensors = {name: _parse_entry(path, name, value, buffer_size) for name, value in parsed.items()}
    _check_layout(path, tensors, buffer_size)
    return tensors, metadata


class ScaledFp8File(SafetensorsHeaderError):
    """A ComfyUI "fp8 scaled" file: its weights are wrong unless the stored scales are applied.

    `problem` says what is wrong without the file name.
    """

    own_advice = True

    def __init__(self, path: Path, problem: str) -> None:
        super().__init__(f"{str(path)!r}: {problem}")
        self.problem = problem


# Keys that only a scaled file has. ComfyUI (comfy/ops.py) stores `<layer>.weight_scale`,
# `<layer>.weight_scale_2`, `<layer>.input_scale` and `<layer>.comfy_quant` (a U8 JSON tensor);
# older files have `<layer>.scale_weight` and `<layer>.scale_input` and a `scaled_fp8` marker.
_SCALED_MARKER = "scaled_fp8"
_SCALE_SUFFIXES = (
    ".scale_weight",
    ".scale_input",
    ".weight_scale",
    ".weight_scale_2",
    ".input_scale",
    ".comfy_quant",
)
_FP8_DTYPES = frozenset({"F8_E4M3", "F8_E5M2"})
_PLAIN_SIBLINGS = frozenset({"weight", "bias"})


def _scaled_fp8_key(header: SafetensorsHeader) -> str | None:
    """The first key that shows the file is scaled fp8, or None.

    Two rules: the known key names, and a structural one for names this app does not know: an
    fp8 tensor `<x>.weight` with a sibling `<x>.<y>` where y is neither `weight` nor `bias` is
    taken as a weight with its scale.
    """
    siblings: dict[str, list[str]] = {}
    fp8_weights: set[str] = set()
    for key, info in header.tensors.items():
        if key == _SCALED_MARKER or key.endswith((f".{_SCALED_MARKER}", *_SCALE_SUFFIXES)):
            return key
        prefix, _, last = key.rpartition(".")
        if last not in _PLAIN_SIBLINGS:
            siblings.setdefault(prefix, []).append(key)
        elif last == "weight" and info.dtype in _FP8_DTYPES:
            fp8_weights.add(prefix)
    return next((keys[0] for prefix, keys in siblings.items() if prefix in fp8_weights), None)


def is_scaled_fp8(header: SafetensorsHeader) -> bool:
    """True when the keys are those of a ComfyUI "fp8 scaled" file.

    Best effort: it goes by key names (see `_scaled_fp8_key`), so a scaled file written with
    names this app has never seen, and no `.weight` sibling, is not detected. Header only.
    """
    return _scaled_fp8_key(header) is not None


def scaled_fp8_error(header: SafetensorsHeader) -> ScaledFp8File | None:
    """The error for a scaled fp8 file (None for any other file); built, not raised."""
    key = _scaled_fp8_key(header)
    if key is None:
        return None
    return ScaledFp8File(
        header.path,
        f"this looks like a ComfyUI fp8 scaled file (the key {short_text(key)} holds a scale): "
        "its weights are stored together with scale tensors that must be multiplied in, and "
        "this app does not apply them, so every value read would be silently wrong. Use the "
        "unscaled version of the model (fp16, bf16, or plain fp8 without scale tensors)",
    )


def refuse_scaled_fp8(header: SafetensorsHeader) -> None:
    """Raise ScaledFp8File when the file is a ComfyUI "fp8 scaled" one; the header is enough."""
    error = scaled_fp8_error(header)
    if error is not None:
        raise error


def open_regular(path: Path) -> tuple[BufferedReader, int]:
    """Open a regular file for reading and return it with its size, closing it on any failure."""
    try:
        # O_NONBLOCK makes opening a FIFO without a writer return at once, so it can be refused;
        # O_NOCTTY keeps a terminal device from becoming the controlling terminal before that.
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOCTTY)
    except ValueError as exc:  # also UnicodeEncodeError
        raise _error(
            path, "invalid path (a NUL byte or characters that cannot be encoded)"
        ) from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            error = SafetensorsHeaderError(
                f"{str(path)!r}: not a regular file (a folder, a device or a pipe). Give the "
                "path of a .safetensors file"
            )
            error.own_advice = True  # the message says what to do: no generic hint is added
            raise error
        return os.fdopen(fd, "rb"), info.st_size
    except BaseException:
        os.close(fd)
        raise


def _error(path: Path, problem: str) -> SafetensorsHeaderError:
    return SafetensorsHeaderError(f"{str(path)!r}: {problem}")


def short_text(value: object) -> str:
    """Render a value read from the file for a message: bounded size whatever the input."""
    if isinstance(value, list):
        shown = ", ".join(short_text(item) for item in value[:_MAX_SHOWN_ITEMS])
        if len(value) > _MAX_SHOWN_ITEMS:
            return f"[{shown}, ... ({len(value)} items)]"
        return f"[{shown}]"
    if isinstance(value, dict):
        return f"<object with {len(value)} entries>"
    if isinstance(value, str):
        value = value[: _MAX_SHOWN_CHARS + 1]
    text = repr(value)
    if len(text) > _MAX_SHOWN_CHARS:
        return text[: _MAX_SHOWN_CHARS - 3] + "..."
    return text


def _is_int(value: object) -> bool:
    # bool is a subclass of int in Python, but never a valid size.
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_json(path: Path, raw: bytes) -> dict[str, Any]:
    objects = 0

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        # Called as each object is built: counting here stops a header full of objects before
        # the whole document is in memory.
        nonlocal objects
        objects += 1
        if objects > _MAX_OBJECTS:
            raise _error(path, f"too many JSON objects in the header (limit {_MAX_OBJECTS})")
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise _error(path, f"duplicate key {short_text(key)} in the header")
            result[key] = value
        return result

    # Checked before converting: int() and float() on a long literal are the costly part.
    def parse_int(literal: str) -> int:
        if len(literal) > _MAX_INT_CHARS:
            raise _error(path, f"integer literal of {len(literal)} characters is too long")
        return int(literal)

    def parse_float(literal: str) -> float:
        if len(literal) > _MAX_FLOAT_CHARS:
            raise _error(path, f"float literal of {len(literal)} characters is too long")
        return float(literal)

    def reject_constant(name: str) -> object:
        raise _error(path, f"invalid JSON constant {name} in the header")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _error(path, f"header is not valid UTF-8 ({exc.reason})") from exc
    try:
        value = json.loads(
            text.rstrip(" "),
            object_pairs_hook=reject_duplicates,
            parse_int=parse_int,
            parse_float=parse_float,
            parse_constant=reject_constant,
        )
    except SafetensorsHeaderError:
        raise
    except (ValueError, RecursionError) as exc:  # JSONDecodeError is a ValueError
        raise _error(path, f"header is not valid JSON ({short_text(str(exc))})") from exc
    if not isinstance(value, dict):
        raise _error(path, "header must be a JSON object")
    return value


def _check_text(path: Path, text: str, what: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _error(path, f"{what} {short_text(text)} contains a lone surrogate") from exc


def _parse_metadata(path: Path, value: object) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise _error(path, f"{METADATA_KEY} must be a JSON object")
    for key, item in value.items():
        if not isinstance(item, str):
            raise _error(path, f"{METADATA_KEY} value for {short_text(key)} must be a string")
        _check_text(path, key, f"{METADATA_KEY} key")
        _check_text(path, item, f"{METADATA_KEY} value for {short_text(key)}:")
    return dict(value)


def _check_name(path: Path, name: str) -> None:
    if not name:
        raise _error(path, "tensor name is empty")
    if name.isprintable():
        return
    char = next(c for c in name if not c.isprintable())
    raise _error(
        path,
        f"tensor name {short_text(name)} contains an unsafe character "
        f"U+{ord(char):04X} (category {unicodedata.category(char)})",
    )


def _expected_nbytes(path: Path, label: str, dtype: str, shape: list[int], buffer_size: int) -> int:
    """Bytes the shape needs, computed dimension by dimension.

    Stops as soon as the size passes the data buffer: no tensor can be bigger than the buffer,
    so a hostile shape never makes the arithmetic expensive.
    """
    if 0 in shape:
        return 0
    total = DTYPE_SIZES[dtype]
    for dim in shape:
        total *= dim
        if total > buffer_size:
            raise _error(
                path,
                f"{label} (shape {short_text(shape)} of {dtype}): data buffer is "
                f"{buffer_size} bytes but the tensors cover {total} bytes or more",
            )
    return total


def _parse_entry(path: Path, name: str, value: object, buffer_size: int) -> TensorInfo:
    _check_name(path, name)
    label = f"tensor {short_text(name)}"
    if not isinstance(value, dict):
        raise _error(path, f"{label} must be a JSON object")
    missing = sorted(_ENTRY_KEYS - value.keys())
    if missing:
        raise _error(path, f"{label} is missing key(s): {', '.join(missing)}")
    extra = sorted(value.keys() - _ENTRY_KEYS)
    if extra:
        raise _error(path, f"{label} has unexpected key(s): {short_text(extra)}")

    dtype = value["dtype"]
    if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
        raise _error(path, f"{label} has unknown dtype {short_text(dtype)}")

    shape = value["shape"]
    if not isinstance(shape, list):
        raise _error(path, f"{label} has an invalid shape {short_text(shape)}")
    if len(shape) > MAX_RANK:
        raise _error(path, f"{label} has rank {len(shape)}, more than the limit of {MAX_RANK}")
    if not all(_is_int(d) and d >= 0 for d in shape):
        raise _error(path, f"{label} has an invalid shape {short_text(shape)}")
    if any(d > _MAX_DIMENSION for d in shape):
        raise _error(path, f"{label} has a dimension over {_MAX_DIMENSION}: {short_text(shape)}")

    offsets = value["data_offsets"]
    if not (
        isinstance(offsets, list)
        and len(offsets) == 2
        and all(_is_int(o) and o >= 0 for o in offsets)
    ):
        raise _error(
            path, f"{label} has invalid data_offsets {short_text(offsets)} (need [begin, end])"
        )
    begin, end = offsets
    if begin > end:
        raise _error(path, f"{label} has data_offsets begin {begin} after end {end}")

    expected = _expected_nbytes(path, label, dtype, shape, buffer_size)
    if end - begin != expected:
        raise _error(
            path,
            f"{label} data_offsets span {end - begin} bytes but shape {short_text(shape)} of "
            f"{dtype} needs {expected} bytes",
        )
    return TensorInfo(name=name, dtype=dtype, shape=tuple(shape), data_offsets=(begin, end))


def _check_layout(path: Path, tensors: Mapping[str, TensorInfo], buffer_size: int) -> None:
    """The tensors must cover the data buffer exactly: no overlap, no hole, no extra bytes."""
    cursor = 0
    for info in sorted(tensors.values(), key=lambda t: t.data_offsets):
        begin, end = info.data_offsets
        if begin < cursor:
            raise _error(path, f"tensor {short_text(info.name)} overlaps the previous tensor")
        if begin > cursor:
            raise _error(
                path,
                f"tensor {short_text(info.name)} leaves a hole of {begin - cursor} bytes before it",
            )
        cursor = end
    if cursor != buffer_size:
        raise _error(
            path, f"data buffer is {buffer_size} bytes but the tensors cover {cursor} bytes"
        )
