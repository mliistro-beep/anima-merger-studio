"""M1.6: weight 0 is bit-exact A for every method, weight 1 bit-exact B where it applies."""

from collections.abc import Callable

import pytest
import torch

from anima_merger.core.methods import (
    CosineRange,
    add_difference,
    cosine_a,
    cosine_b,
    model_stock,
    slerp,
    weighted_sum,
)
from tests.unit.methods_helpers import bits, poisoned, rand, tricky

RANGE = CosineRange(low=0.2, high=0.8)
A = tricky()
B_BAD = poisoned()


AT_ZERO: dict[str, Callable[[], torch.Tensor]] = {
    "weighted_sum": lambda: weighted_sum(A, B_BAD, 0.0),
    "add_difference": lambda: add_difference(A, B_BAD, -B_BAD, 0.0),
    "slerp": lambda: slerp(A, B_BAD, 0.0),
    "model_stock": lambda: model_stock(A, [B_BAD, B_BAD * 2], 0.0),
    "cosine_a": lambda: cosine_a(A, B_BAD, 0.5, RANGE, 0.0),
    "cosine_b": lambda: cosine_b(A, B_BAD, 0.5, RANGE, 0.0),
}


@pytest.mark.parametrize("name", sorted(AT_ZERO))
def test_weight_zero_is_bit_exact_a_even_with_negative_zero_and_a_poisoned_b(name: str) -> None:
    result = AT_ZERO[name]()
    assert result.dtype == torch.float32
    assert bits(result) == bits(A)
    assert result.data_ptr() != A.data_ptr()


def test_weight_zero_with_b_minus_c_overflowing_keeps_a() -> None:
    big = torch.full((6,), 3e38)
    assert bits(add_difference(A, big, -big, 0.0)) == bits(A)


@pytest.mark.parametrize("method", [weighted_sum, slerp])
def test_weight_one_is_bit_exact_b_even_with_a_poisoned_a(method) -> None:  # type: ignore[no-untyped-def]
    b = tricky().flip(0)
    result = method(B_BAD, b, 1.0)
    assert bits(result) == bits(b)
    assert result.data_ptr() != b.data_ptr()


@pytest.mark.parametrize("method", [weighted_sum, slerp])
def test_weight_zero_and_one_give_float32_for_half_precision_inputs(method) -> None:  # type: ignore[no-untyped-def]
    a, b = rand(8, seed=1).to(torch.bfloat16), rand(8, seed=2).to(torch.bfloat16)
    assert bits(method(a, b, 0.0)) == bits(a.float())
    assert bits(method(a, b, 1.0)) == bits(b.float())


def test_cosine_with_a_zero_effective_factor_is_bit_exact_a() -> None:
    # k = 0 for the most similar tensor in cosine_a and for the most different in cosine_b.
    assert bits(cosine_a(A, B_BAD, RANGE.high, RANGE, 1.0)) == bits(A)
    assert bits(cosine_b(A, B_BAD, RANGE.low, RANGE, 1.0)) == bits(A)


def test_cosine_does_not_overflow_where_the_blend_is_finite() -> None:
    # B - A overflows float32 here, but A * (1 - f) + B * f is finite (zero for f = 0.5).
    a, b = torch.full((4,), 3e38), torch.full((4,), -3e38)
    assert torch.equal(cosine_a(a, b, 0.5, RANGE, 1.0), torch.zeros(4))
    assert torch.equal(cosine_b(a, b, 0.5, RANGE, 1.0), torch.zeros(4))


def test_cosine_b_follows_the_algebra_f_is_w_times_one_minus_k() -> None:
    a, b = rand(30, seed=1), rand(30, seed=2)
    k, w = 0.25, 0.8  # similarity 0.65 in RANGE gives k = (0.8 - 0.65) / 0.6 = 0.25
    f = w * (1 - k)
    expected = a * (1 - f) + b * f
    assert torch.allclose(cosine_b(a, b, 0.65, RANGE, w), expected, atol=1e-6)
    auto = b + k * (a - b)
    assert torch.allclose(cosine_b(a, b, 0.65, RANGE, 1.0), auto, atol=1e-6)
    assert torch.allclose(cosine_b(a, b, 0.65, RANGE, w), a + w * (auto - a), atol=1e-6)
