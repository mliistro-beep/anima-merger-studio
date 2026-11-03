"""Plans and payloads for the tests of core/io_write.py (sizes hard-coded on purpose)."""

import math
from collections.abc import Iterator, Mapping

from anima_merger.core.io_write import PlannedTensor

SIZES: Mapping[str, int] = {"F16": 2, "BF16": 2, "F32": 4, "I64": 8, "U8": 1, "BOOL": 1}

# Deliberately not sorted by name: the file keeps the plan order.
MIXED_SPEC: Mapping[str, tuple[str, tuple[int, ...]]] = {
    "z.weight": ("F32", (3, 2)),
    "a.bias": ("F16", (5,)),
    "m.scale": ("BF16", (2, 2)),
    "k.index": ("I64", (3,)),
    "b.mask": ("U8", (7,)),
    "c.flag": ("BOOL", (3,)),
    "d.empty": ("F32", (0, 4)),
}


def plan_of(spec: Mapping[str, tuple[str, tuple[int, ...]]]) -> list[PlannedTensor]:
    return [PlannedTensor(name, dtype, shape) for name, (dtype, shape) in spec.items()]


def nbytes(item: PlannedTensor) -> int:
    return SIZES[item.dtype] * math.prod(item.shape)


def payload(item: PlannedTensor, seed: int = 1) -> bytes:
    """Distinct, reproducible bytes for a tensor (the seed makes tensors differ)."""
    return bytes((seed * 31 + i * 7 + len(item.name)) % 251 for i in range(nbytes(item)))


def stream_of(plan: list[PlannedTensor]) -> Iterator[tuple[str, bytes]]:
    for index, item in enumerate(plan):
        yield item.name, payload(item, index + 1)
