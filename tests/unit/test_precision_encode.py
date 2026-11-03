"""M1.4 part B: encode_tensor turns a float32 tensor into the little-endian bytes of a precision."""

import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.precision import (
    FP8_MAX,
    Precision,
    PrecisionError,
    PrecisionOverflow,
    encode_tensor,
    fp8_loss_warning,
)

PATH = Path("/models/source.safetensors")


def encode(values: list[float] | torch.Tensor, precision: Precision, name: str = "w") -> bytes:
    tensor = values if isinstance(values, torch.Tensor) else torch.tensor(values)
    return bytes(encode_tensor(tensor, precision, path=PATH, name=name).data)


def test_the_precisions_and_their_safetensors_names() -> None:
    assert {p.name: p.dtype_name for p in Precision} == {
        "FP32": "F32",
        "BF16": "BF16",
        "FP16": "F16",
        "FP8": "F8_E4M3",
    }
    assert [p.value for p in Precision] == ["fp32", "bf16", "fp16", "fp8"]


def test_fp32_bytes_are_little_endian() -> None:
    assert encode([1.5, -2.0], Precision.FP32) == struct.pack("<2f", 1.5, -2.0)


def test_fp16_bytes_are_little_endian() -> None:
    data = encode([1.0, -2.0, 0.5], Precision.FP16)
    assert data == b"\x00\x3c\x00\xc0\x00\x38"
    assert struct.unpack("<3e", data) == (1.0, -2.0, 0.5)
    assert np.frombuffer(data, dtype="<f2").tolist() == [1.0, -2.0, 0.5]


def test_bf16_bytes_are_little_endian() -> None:
    data = encode([1.0, -2.0], Precision.BF16)
    assert data == b"\x80\x3f\x00\xc0"
    # BF16 is the top half of a float32: put the two zero bytes back and read it as float32.
    widened = b"\x00\x00" + data[0:2] + b"\x00\x00" + data[2:4]
    assert struct.unpack("<2f", widened) == (1.0, -2.0)


def test_fp8_bytes() -> None:
    assert encode([1.0, -1.0, 0.0, 448.0, -448.0], Precision.FP8) == bytes(
        [0x38, 0xB8, 0x00, 0x7E, 0xFE]
    )


def float32_from_bits(bits: int) -> torch.Tensor:
    return torch.tensor([struct.unpack("<f", struct.pack("<I", bits))[0]])


def test_bf16_rounds_to_nearest_even() -> None:
    # 1 + 2^-8 is exactly between 1.0 and 1 + 2^-7: ties go to the even mantissa (1.0).
    assert encode(float32_from_bits(0x3F808000), Precision.BF16) == b"\x80\x3f"
    # 1 + 3 * 2^-8 is between 1 + 2^-7 and 1 + 2^-6: the even one is 1 + 2^-6.
    assert encode(float32_from_bits(0x3F818000), Precision.BF16) == b"\x82\x3f"
    # not a tie: rounds up, not truncated
    assert encode(float32_from_bits(0x3F80C000), Precision.BF16) == b"\x81\x3f"


def test_fp16_rounds_to_nearest_even() -> None:
    assert encode([1.0 + 2**-11], Precision.FP16) == b"\x00\x3c"  # tie: even
    assert encode([1.0 + 3 * 2**-11], Precision.FP16) == b"\x02\x3c"


def test_fp8_rounds_to_the_nearest_value() -> None:
    # e4m3 has 3 mantissa bits: between 0.25 and 0.5 the step is 2^-5, so 0.3 becomes 0.3125.
    data = encode([0.3], Precision.FP8)
    assert torch.frombuffer(bytearray(data), dtype=torch.float8_e4m3fn).float().item() == 0.3125


@pytest.mark.parametrize(
    ("precision", "value"),
    [
        (Precision.FP16, 70000.0),
        (Precision.FP16, -70000.0),
        (Precision.FP16, 65520.0),  # rounds up to infinity
        (Precision.BF16, 3.4028234e38),  # the float32 maximum rounds up to infinity
        (Precision.FP8, 449.0),
        (Precision.FP8, -1000.0),
    ],
)
def test_a_value_that_would_overflow_is_an_error_naming_the_tensor(
    precision: Precision, value: float
) -> None:
    with pytest.raises(PrecisionOverflow) as caught:
        encode([1.0, value], precision, name="net.blocks.3.mlp.layer1.weight")
    text = str(caught.value)
    assert str(PATH) in text
    assert "net.blocks.3.mlp.layer1.weight" in text
    assert precision.value in text
    assert "fp32" in text  # what to do: keep a wider precision
    assert isinstance(caught.value, PrecisionError)
    assert isinstance(caught.value, AnimaMergerError)


@pytest.mark.parametrize(
    ("precision", "value"),
    [
        (Precision.FP16, 65504.0),
        (Precision.FP16, -65504.0),
        (Precision.BF16, 3.38e38),
        (Precision.FP8, 448.0),
        (Precision.FP8, -448.0),
        (Precision.FP32, 3.4028234e38),
    ],
)
def test_the_largest_value_of_the_precision_is_not_an_overflow(
    precision: Precision, value: float
) -> None:
    assert len(encode([value], precision)) > 0


def test_the_fp8_limit_is_a_named_constant() -> None:
    assert FP8_MAX == 448.0


def test_a_value_that_is_not_finite_is_refused() -> None:
    for bad in (float("nan"), float("inf")):
        with pytest.raises(PrecisionError, match="NaN or infinite"):
            encode([1.0, bad], Precision.FP16)


def test_values_rounded_to_zero_are_counted_not_refused() -> None:
    tensor = torch.tensor([1e-5, 0.0, 1.0, -1e-5])
    encoded = encode_tensor(tensor, Precision.FP8, path=PATH, name="w")
    assert (encoded.nonzero, encoded.zeroed) == (3, 2)
    assert bytes(encoded.data)[0] == 0x00
    assert bytes(encoded.data)[3] == 0x80  # a negative zero counts as zero too


def test_fp16_underflow_is_counted() -> None:
    encoded = encode_tensor(torch.tensor([1e-9, 1.0]), Precision.FP16, path=PATH, name="w")
    assert (encoded.nonzero, encoded.zeroed) == (2, 1)


def test_nothing_is_counted_as_zeroed_when_every_value_survives() -> None:
    encoded = encode_tensor(torch.tensor([0.5, 0.0]), Precision.BF16, path=PATH, name="w")
    assert (encoded.nonzero, encoded.zeroed) == (1, 0)


def test_shapes_scalars_and_empty_tensors() -> None:
    assert encode(torch.tensor(2.0), Precision.FP16) == b"\x00\x40"
    assert encode(torch.empty((0, 4)), Precision.FP8) == b""
    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    expected = struct.pack("<4e", 1.0, 2.0, 3.0, 4.0)
    assert encode(matrix, Precision.FP16) == expected


def test_a_transposed_view_is_encoded_in_logical_row_major_order() -> None:
    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).t()
    assert encode(matrix, Precision.FP16) == struct.pack("<4e", 1.0, 3.0, 2.0, 4.0)


def test_the_data_is_a_buffer_the_writer_accepts() -> None:
    data = encode_tensor(torch.ones(3), Precision.BF16, path=PATH, name="w").data
    view = memoryview(data)
    assert view.c_contiguous
    assert view.nbytes == 6


def test_the_fp8_warning_gives_the_measured_share_and_says_it_is_unverified() -> None:
    text = fp8_loss_warning(nonzero=200, zeroed=50)
    assert "25.0%" in text
    assert "50 of 200" in text
    assert "not verified" in text
    assert "bf16" in text or "fp16" in text


def test_the_fp8_warning_without_any_value() -> None:
    assert "0.0%" in fp8_loss_warning(nonzero=0, zeroed=0)
