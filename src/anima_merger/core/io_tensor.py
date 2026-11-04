"""Read the data of a few tiny tensors (scalars such as LoRA alphas) from a safetensors file.

Everything else in the app reads tensors lazily and in bulk; this is only for single values that
decide how a file is understood. The header must have been read by `read_header`, which has
already checked that the offsets are inside the file. The file is reopened as a regular file only
(same rules as the header reader) and read with seeks, never mapped. Because the file is opened
again after its header was read, the size and the length prefix are compared with the header
first: a file that was replaced or edited in between is refused, not read at stale offsets.
"""

import math
import struct
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType

from anima_merger.core.io import (
    SafetensorsHeader,
    SafetensorsHeaderError,
    TensorInfo,
    open_regular,
    short_text,
)

_LENGTH_BYTES = 8
# dtype -> (struct format of the value, bytes added in front to widen it to a float32)
_FLOAT_FORMATS = {
    "F64": ("<d", b""),
    "F32": ("<f", b""),
    "F16": ("<e", b""),
    "BF16": ("<f", b"\x00\x00"),
}
_SCALAR_SHAPES = ((), (1,))


class ScalarReadError(SafetensorsHeaderError):
    """A requested tensor is not a readable single number; `problem` says why (no file name)."""

    def __init__(self, path: Path, problem: str) -> None:
        super().__init__(f"{str(path)!r}: {problem}")
        self.problem = problem


class FileChanged(SafetensorsHeaderError):
    """The file is not the one whose header was read: it was replaced, edited or cut."""

    own_advice = True

    def __init__(self, path: Path) -> None:
        super().__init__(
            f"{str(path)!r}: the file changed while it was being read. Read the file again; "
            "if it is still being copied or downloaded, wait until that ends"
        )


def read_scalars(header: SafetensorsHeader, keys: Iterable[str]) -> Mapping[str, float]:
    """The values of tensors with shape () or (1,) and dtype F64, F32, F16 or BF16.

    The file is opened once, whatever the number of keys (none: it is not opened). A missing
    key, another shape or dtype and a value that is not a finite number raise ScalarReadError.
    A file that is not the one the header was read from (size or length prefix differ, or it
    ends early) raises FileChanged. OSError from opening the file propagates
    unchanged.
    """
    wanted = tuple(dict.fromkeys(keys))
    infos = {key: _scalar_info(header, key) for key in wanted}
    if not wanted:
        return MappingProxyType({})
    path = header.path
    handle, size = open_regular(path)
    values: dict[str, float] = {}
    with handle:
        prefix = handle.read(_LENGTH_BYTES)
        if size != header.file_size or prefix != struct.pack("<Q", header.header_size):
            raise FileChanged(path)
        base = _LENGTH_BYTES + header.header_size
        for key in sorted(wanted, key=lambda name: infos[name].data_offsets[0]):
            info = infos[key]
            handle.seek(base + info.data_offsets[0])
            raw = handle.read(info.nbytes)
            if len(raw) != info.nbytes:
                raise FileChanged(path)
            values[key] = _decode(path, key, info, raw)
    return MappingProxyType({key: values[key] for key in wanted})


def _scalar_info(header: SafetensorsHeader, key: str) -> TensorInfo:
    label = f"tensor {short_text(key)}"
    info = header.tensors.get(key)
    if info is None:
        raise ScalarReadError(
            header.path, f"there is no {label}. The file is not what it was expected to be"
        )
    if info.shape not in _SCALAR_SHAPES:
        raise ScalarReadError(
            header.path, f"{label} holds more than a single value (shape {short_text(info.shape)})"
        )
    if info.dtype not in _FLOAT_FORMATS:
        raise ScalarReadError(
            header.path,
            f"{label} has dtype {info.dtype}; a single value must be F64, F32, F16 or BF16",
        )
    return info


def _decode(path: Path, key: str, info: TensorInfo, raw: bytes) -> float:
    form, pad = _FLOAT_FORMATS[info.dtype]
    (value,) = struct.unpack(form, pad + raw)
    if not math.isfinite(value):
        raise ScalarReadError(
            path,
            f"tensor {short_text(key)} is not a finite number ({value!r}). The file is damaged",
        )
    return float(value)
