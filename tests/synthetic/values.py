"""Deterministic tensor content: zeros or seeded random values, in the file's byte order.

Safetensors stores little-endian values. BF16 is the top 16 bits of a float32, so its
little-endian bytes are the upper two bytes of the little-endian float32. The conversion
truncates (it does not round): a finite float32 keeps its exponent, so it can never become NaN
or Inf. A Python float is first converted to float32 (rounded to nearest) and then truncated.

encode_scalar accepts only finite values inside the range of the dtype (F16: |x| <= 65504;
BF16 and F32: |x| <= the float32 maximum) and raises ValueError otherwise. encode_values only
draws values in [-0.25, 0.25], which are always representable.
"""

import random
import struct
from typing import Literal, get_args

Dtype = Literal["BF16", "F16", "F32"]
ValueMode = Literal["zeros", "random"]

VALUE_RANGE = 0.25
SUPPORTED_DTYPES: tuple[str, ...] = get_args(Dtype)
VALUE_MODES: tuple[str, ...] = get_args(ValueMode)
F16_MAX = 65504.0
F32_MAX = 3.4028234663852886e38


def _check_dtype(dtype: str) -> None:
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"unsupported dtype {dtype!r} (supported: {', '.join(SUPPORTED_DTYPES)})")


def _pack(dtype: Dtype, numbers: list[float]) -> bytes:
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


def encode_values(dtype: Dtype, count: int, values: ValueMode, rng: random.Random) -> bytes:
    """Bytes of `count` values: all zero, or uniform in [-0.25, 0.25] drawn from `rng`."""
    _check_dtype(dtype)
    if values not in VALUE_MODES:
        raise ValueError(f"values must be one of {VALUE_MODES}, got {values!r}")
    if values == "zeros":
        size = 4 if dtype == "F32" else 2
        return bytes(size * count)
    return _pack(dtype, [rng.uniform(-VALUE_RANGE, VALUE_RANGE) for _ in range(count)])


def check_scalar(dtype: Dtype, number: float) -> None:
    """Raise ValueError unless `number` is finite and inside the range of `dtype`."""
    _check_dtype(dtype)
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{number!r} is not finite")
    limit = F16_MAX if dtype == "F16" else F32_MAX
    if abs(number) > limit:
        raise ValueError(f"{number!r} is outside the {dtype} range (|x| <= {limit!r})")


def encode_scalar(dtype: Dtype, number: float) -> bytes:
    """Bytes of one finite value inside the range of `dtype` (used for the LoRA alpha tensors)."""
    check_scalar(dtype, number)
    return _pack(dtype, [number])
