"""Helpers that write safetensors files (valid and broken) for tests.

Tensor data is zero-filled unless the caller gives the bytes of some tensors (`data`).

The dtype table below exists only to compute data sizes when writing files. Tests that check
what the reader reports must hard-code their expected sizes instead of using it.
"""

import json
import math
import struct
from collections.abc import Mapping
from pathlib import Path

DTYPE_SIZES: Mapping[str, int] = {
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


def write_raw(path: Path, content: bytes) -> Path:
    """Write the given bytes as they are."""
    path.write_bytes(content)
    return path


def write_with_header_bytes(
    path: Path, header: bytes, data: bytes = b"", *, declared_size: int | None = None
) -> Path:
    """Write an 8-byte length, the raw header bytes and a data buffer.

    `declared_size` overrides the length written in the first 8 bytes.
    """
    size = len(header) if declared_size is None else declared_size
    return write_raw(path, struct.pack("<Q", size) + header + data)


def write_with_header(
    path: Path, header: object, data: bytes = b"", *, pad_to: int | None = None
) -> Path:
    """Write a file whose header is the JSON encoding of `header` (any JSON value).

    `pad_to` pads the JSON with trailing spaces up to that many bytes.
    """
    raw = json.dumps(header).encode("utf-8")
    if pad_to is not None:
        raw = raw.ljust(pad_to, b" ")
    return write_with_header_bytes(path, raw, data)


def write_safetensors(
    path: Path,
    tensors: Mapping[str, tuple[str, tuple[int, ...]]],
    metadata: Mapping[str, str] | None = None,
    *,
    pad_to: int | None = None,
    data: Mapping[str, bytes] | None = None,
) -> Path:
    """Write a valid safetensors file; `tensors` maps name -> (dtype, shape).

    `data` maps tensor names to their raw bytes (little-endian); tensors without an entry are
    zero-filled. An unknown name or a wrong size raises ValueError.
    """
    given = {} if data is None else data
    unknown = sorted(set(given) - set(tensors))
    if unknown:
        raise ValueError(f"data for tensors that are not in the file: {unknown[0]!r}")
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, shape) in tensors.items():
        size = math.prod(shape) * DTYPE_SIZES[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + size],
        }
        raw = given.get(name)
        if raw is None:
            raw = bytes(size)
        elif len(raw) != size:
            raise ValueError(f"data for {name!r} is {len(raw)} bytes, the tensor needs {size}")
        chunks.append(raw)
        offset += size
    return write_with_header(path, header, b"".join(chunks), pad_to=pad_to)


def write_many_empty_tensors(path: Path, count: int) -> Path:
    """Write a file with `count` zero-size U8 tensors, building the header in one pass."""
    entries = ",".join(
        f'"t{i}":{{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}' for i in range(count)
    )
    return write_with_header_bytes(path, f"{{{entries}}}".encode())
