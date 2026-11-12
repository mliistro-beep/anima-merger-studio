"""Helpers of the conversion tests: read a written file back, build odd source files."""

import math
import os
import struct
from pathlib import Path

import torch
from safetensors import safe_open

from anima_merger.core.io import read_header
from tests.st_files import DTYPE_SIZES, write_with_header

Stored = dict[str, tuple[str, tuple[int, ...], bytes]]


def stored(path: Path) -> Stored:
    """name -> (dtype, shape, bytes), in the order of the data offsets of the file."""
    header = read_header(path)
    raw = path.read_bytes()
    base = 8 + header.header_size
    infos = sorted(header.tensors.values(), key=lambda info: info.data_offsets)
    return {
        info.name: (
            info.dtype,
            info.shape,
            raw[base + info.data_offsets[0] : base + info.data_offsets[1]],
        )
        for info in infos
    }


def reference_tensors(path: Path) -> dict[str, torch.Tensor]:
    """The tensors as the reference safetensors library reads them (not our reader)."""
    with safe_open(str(path), framework="pt") as handle:
        return {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118


def replace_file(path: Path, content: bytes) -> None:
    """Put another file under the name `path`, as someone else would: the replacement is written
    under a second name while the old file is alive, then renamed over it, so the new file never
    gets the inode of the old one (a file system may reuse an inode freed by unlink at once)."""
    other = path.with_name(path.name + ".other")
    other.write_bytes(content)
    os.replace(other, path)


def names_in_dir(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def f32_bytes(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def write_reversed(
    path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]], metadata: dict[str, str]
) -> Path:
    """A file whose JSON lists the tensors in the reverse of their data order."""
    header: dict[str, object] = {"__metadata__": metadata} if metadata else {}
    entries: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        assert len(raw) == math.prod(shape) * DTYPE_SIZES[dtype]
        entries[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    for name in reversed(list(entries)):
        header[name] = entries[name]
    return write_with_header(path, header, b"".join(chunks))


def poke_f32(path: Path, key: str, index: int, value: float) -> None:
    """Overwrite one float32 of an F32 tensor of an existing file."""
    header = read_header(path)
    info = header.tensors[key]
    assert info.dtype == "F32"
    position = 8 + header.header_size + info.data_offsets[0] + 4 * index
    with path.open("r+b") as handle:
        handle.seek(position)
        handle.write(struct.pack("<f", value))
