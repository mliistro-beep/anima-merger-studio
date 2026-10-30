"""Small readers shared by the tests of the synthetic generator."""

import struct
from pathlib import Path

from anima_merger.core.io import read_header


def decode_bf16(raw: bytes) -> list[float]:
    """Decode little-endian BF16 bytes: the top half of a float32, so two zero bytes in front."""
    return [struct.unpack("<f", b"\x00\x00" + raw[i : i + 2])[0] for i in range(0, len(raw), 2)]


def tensor_bytes(path: Path, name: str) -> bytes:
    """Raw bytes of one tensor of a safetensors file, found through its header."""
    header = read_header(path)
    info = header.tensors[name]
    start = 8 + header.header_size + info.data_offsets[0]
    return path.read_bytes()[start : start + info.nbytes]
