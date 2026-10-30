"""Deterministic tensor content: zeros or seeded random values, in the file's byte order.

Safetensors stores little-endian values. BF16 is the top 16 bits of a float32, so its
little-endian bytes are the upper two bytes of the little-endian float32 (truncation, no
rounding: a finite value of small magnitude can never become NaN or Inf).
"""

import random
import struct

VALUE_RANGE = 0.25
SUPPORTED_DTYPES = ("BF16", "F16", "F32")
VALUE_MODES = ("zeros", "random")


def _check_dtype(dtype: str) -> None:
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"unsupported dtype {dtype!r} (supported: {', '.join(SUPPORTED_DTYPES)})")


def _pack(dtype: str, numbers: list[float]) -> bytes:
    count = len(numbers)
    if dtype == "F16":
        return struct.pack(f"<{count}e", *numbers)
    packed = struct.pack(f"<{count}f", *numbers)
    if dtype == "F32":
        return packed
    out = bytearray(2 * count)
    out[0::2] = packed[2::4]
    out[1::2] = packed[3::4]
    return bytes(out)


def encode_values(dtype: str, count: int, values: str, rng: random.Random) -> bytes:
    """Bytes of `count` values: all zero, or uniform in [-0.25, 0.25] drawn from `rng`."""
    _check_dtype(dtype)
    if values not in VALUE_MODES:
        raise ValueError(f"values must be one of {VALUE_MODES}, got {values!r}")
    if values == "zeros":
        size = 4 if dtype == "F32" else 2
        return bytes(size * count)
    return _pack(dtype, [rng.uniform(-VALUE_RANGE, VALUE_RANGE) for _ in range(count)])


def encode_scalar(dtype: str, number: float) -> bytes:
    """Bytes of one value (used for the LoRA alpha tensors)."""
    _check_dtype(dtype)
    return _pack(dtype, [number])
