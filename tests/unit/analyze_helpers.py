"""Helpers of the analysis tests: tiny checkpoints with chosen values, so results can be
computed by hand."""

import math
import struct
from collections.abc import Callable, Collection, Mapping
from pathlib import Path

from tests.st_files import DTYPE_SIZES, write_safetensors
from tests.synthetic import PREFIX_BASE, TINY_DIMS, SyntheticDims, checkpoint_layout

Fill = Callable[[str, tuple[int, ...]], float]


def encode(dtype: str, value: float, count: int) -> bytes:
    """`count` copies of `value` as little-endian bytes (NaN and infinity allowed)."""
    if dtype not in ("F64", "F16", "F32", "BF16"):
        return bytes(DTYPE_SIZES[dtype] * count)
    if dtype == "F64":
        return struct.pack("<d", value) * count
    if dtype == "F16":
        return struct.pack("<e", value) * count
    packed = struct.pack("<f", value)
    return (packed if dtype == "F32" else packed[2:]) * count


def count_of(shape: tuple[int, ...]) -> int:
    return math.prod(shape)


def write_model(
    path: Path,
    *,
    blocks: int = 28,
    prefix: str = PREFIX_BASE,
    dtype: str = "F32",
    fill: Fill | None = None,
    dtypes: Mapping[str, str] | None = None,
    metadata: Mapping[str, str] | None = None,
    dims: SyntheticDims = TINY_DIMS,
    drop: Collection[str] = (),
    add: Mapping[str, tuple[int, ...]] | None = None,
) -> Path:
    """A checkpoint where every tensor is constant: `fill(canonical key, shape)` gives the
    value (default 1.0); `dtypes` maps canonical keys to another dtype than `dtype`; `drop`
    removes canonical keys and `add` adds keys (relative to the prefix, or absolute when they
    do not start a known group: `add` keys are written as they are, after the prefix)."""
    layout = {
        key: shape
        for key, shape in checkpoint_layout(blocks, prefix=prefix, dims=dims).items()
        if key[len(prefix) :] not in drop
    }
    layout.update({prefix + key: shape for key, shape in (add or {}).items()})
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    for key, shape in layout.items():
        canonical = key[len(prefix) :]
        kind = (dtypes or {}).get(canonical, dtype)
        value = 1.0 if fill is None else fill(canonical, shape)
        tensors[key] = (kind, shape)
        data[key] = encode(kind, value, count_of(shape))
    return write_safetensors(path, tensors, metadata, data=data)
