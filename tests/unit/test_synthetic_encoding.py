"""Tensor content encoding of the synthetic generator (encode_values, encode_scalar)."""

import random
import struct

import pytest

from tests.synthetic import encode_scalar, encode_values
from tests.unit.synthetic_helpers import decode_bf16

F32_MAX = struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]


def test_encode_zeros() -> None:
    assert encode_values("BF16", 3, "zeros", random.Random(0)) == bytes(6)
    assert encode_values("F32", 2, "zeros", random.Random(0)) == bytes(8)


def test_encode_random_sizes_and_range() -> None:
    for dtype, size in (("BF16", 2), ("F16", 2), ("F32", 4)):
        raw = encode_values(dtype, 50, "random", random.Random(1))  # type: ignore[arg-type]
        assert len(raw) == 50 * size
        assert any(raw)
    values = decode_bf16(encode_values("BF16", 200, "random", random.Random(2)))
    assert all(abs(v) <= 0.25 for v in values)
    assert len({round(v, 6) for v in values}) > 20


def test_encode_f32_is_little_endian() -> None:
    raw = encode_values("F32", 10, "random", random.Random(3))
    assert all(abs(v) <= 0.25 for v in struct.unpack("<10f", raw))


def test_encode_bf16_is_the_top_half_of_float32() -> None:
    expected = random.Random(7).uniform(-0.25, 0.25)
    raw = encode_values("BF16", 1, "random", random.Random(7))
    assert raw == struct.pack("<f", expected)[2:]


def test_encode_rejects_unknown_input() -> None:
    with pytest.raises(ValueError, match="dtype"):
        encode_values("I8", 1, "zeros", random.Random(0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="values"):
        encode_values("BF16", 1, "ones", random.Random(0))  # type: ignore[arg-type]


# --- hand-picked values ---------------------------------------------------------------------


def test_bf16_known_bytes() -> None:
    assert encode_scalar("BF16", 1.0) == b"\x80\x3f"
    assert encode_scalar("BF16", -2.0) == b"\x00\xc0"
    assert encode_scalar("BF16", 0.0) == b"\x00\x00"


def test_bf16_truncates_instead_of_rounding() -> None:
    value = struct.unpack("<f", struct.pack("<I", 0x3F80FFFF))[0]  # low 16 bits are 0xFFFF
    assert encode_scalar("BF16", value) == b"\x80\x3f"  # rounding would give 0x3f81


def test_bf16_negative_truncation_goes_toward_zero() -> None:
    value = struct.unpack("<f", struct.pack("<I", 0xBF80FFFF))[0]
    assert encode_scalar("BF16", value) == b"\x80\xbf"


def test_f16_known_bytes_and_byte_order() -> None:
    raw = encode_scalar("F16", 1.5)
    assert raw == b"\x00\x3e"  # 0x3e00, little-endian
    assert struct.unpack("<e", raw) == (1.5,)
    assert struct.unpack("<e", encode_scalar("F16", -0.25)) == (-0.25,)
    assert struct.unpack("<e", encode_scalar("F16", 65504.0)) == (65504.0,)


def test_f32_known_bytes_and_byte_order() -> None:
    raw = encode_scalar("F32", 1.5)
    assert raw == b"\x00\x00\xc0\x3f"
    assert struct.unpack("<f", raw) == (1.5,)
    assert struct.unpack("<f", encode_scalar("F32", F32_MAX)) == (F32_MAX,)


@pytest.mark.parametrize("dtype", ["BF16", "F16", "F32"])
@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_scalar_rejects_nan_and_inf(dtype: str, number: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        encode_scalar(dtype, number)  # type: ignore[arg-type]


@pytest.mark.parametrize("number", [65504.5, 65520.0, 1e6, -65505.0, 1e300])
def test_f16_scalar_rejects_out_of_range(number: float) -> None:
    with pytest.raises(ValueError, match="range"):
        encode_scalar("F16", number)


@pytest.mark.parametrize("dtype", ["BF16", "F32"])
@pytest.mark.parametrize("number", [3.5e38, -3.5e38, 1e300])
def test_float32_based_scalar_rejects_out_of_range(dtype: str, number: float) -> None:
    with pytest.raises(ValueError, match="range"):
        encode_scalar(dtype, number)  # type: ignore[arg-type]


def test_bf16_float32_max_stays_finite() -> None:
    top = decode_bf16(encode_scalar("BF16", F32_MAX))[0]
    assert top == top
    assert abs(top) < float("inf")


def test_scalar_rejects_unknown_dtype() -> None:
    with pytest.raises(ValueError, match="dtype"):
        encode_scalar("I8", 1.0)  # type: ignore[arg-type]
