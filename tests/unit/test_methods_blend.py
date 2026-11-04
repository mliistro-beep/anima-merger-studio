"""M1.6: weighted_sum and add_difference, the two plain blends."""

import math

import pytest
import torch

from anima_merger.core.methods import (
    InvalidMethodWeight,
    MethodError,
    NonFiniteResult,
    ShapeMismatch,
    add_difference,
    weighted_sum,
)
from tests.unit.methods_helpers import rand

BAD_WEIGHTS = [math.nan, math.inf, -math.inf]


def test_weighted_sum_weight_zero_is_exactly_a() -> None:
    a, b = rand(64, 33, seed=1), rand(64, 33, seed=2)
    assert torch.equal(weighted_sum(a, b, 0.0), a)


def test_weighted_sum_weight_one_is_exactly_b() -> None:
    a, b = rand(64, 33, seed=1), rand(64, 33, seed=2, scale=1e-3)
    assert torch.equal(weighted_sum(a, b, 1.0), b)


def test_weighted_sum_known_value() -> None:
    a, b = torch.tensor([0.0, 10.0]), torch.tensor([4.0, 20.0])
    assert torch.allclose(weighted_sum(a, b, 0.25), torch.tensor([1.0, 12.5]))


def test_weighted_sum_extrapolates_outside_zero_one() -> None:
    a, b = torch.tensor([1.0]), torch.tensor([3.0])
    assert torch.allclose(weighted_sum(a, b, 1.5), torch.tensor([4.0]))
    assert torch.allclose(weighted_sum(a, b, -0.5), torch.tensor([0.0]))


def test_weighted_sum_identical_inputs_give_a() -> None:
    a = rand(50, seed=3)
    assert torch.allclose(weighted_sum(a, a.clone(), 0.37), a, rtol=1e-6)


def test_weighted_sum_does_not_modify_inputs_and_returns_a_new_tensor() -> None:
    a, b = rand(8, seed=4), rand(8, seed=5)
    a0, b0 = a.clone(), b.clone()
    for weight in (0.0, 0.5, 1.0):
        result = weighted_sum(a, b, weight)
        assert result.data_ptr() not in (a.data_ptr(), b.data_ptr())
    assert torch.equal(a, a0)
    assert torch.equal(b, b0)


def test_weighted_sum_works_in_float32_for_half_inputs() -> None:
    a, b = rand(8, seed=4).to(torch.bfloat16), rand(8, seed=5).to(torch.bfloat16)
    result = weighted_sum(a, b, 0.5)
    assert result.dtype == torch.float32
    assert torch.allclose(result, (a.float() + b.float()) / 2)


@pytest.mark.parametrize("shape", [(), (1,), (0,), (0, 4), (2, 1, 3, 1, 2, 1, 2, 1)])
def test_weighted_sum_odd_shapes(shape: tuple[int, ...]) -> None:
    a, b = rand(*shape, seed=6), rand(*shape, seed=7)
    assert weighted_sum(a, b, 0.0).shape == shape
    assert torch.equal(weighted_sum(a, b, 1.0), b)


def test_weighted_sum_shape_mismatch_is_a_typed_error() -> None:
    with pytest.raises(ShapeMismatch, match=r"\(3, 2\).*\(2, 3\)"):
        weighted_sum(rand(2, 3), rand(3, 2), 0.5)


@pytest.mark.parametrize("weight", BAD_WEIGHTS)
def test_weighted_sum_refuses_a_non_finite_weight(weight: float) -> None:
    with pytest.raises(InvalidMethodWeight, match="finite"):
        weighted_sum(rand(2), rand(2), weight)


def test_errors_share_one_base_that_is_a_value_error() -> None:
    assert issubclass(ShapeMismatch, MethodError)
    assert issubclass(MethodError, ValueError)


def test_weighted_sum_overflow_raises_and_names_what_to_do() -> None:
    big = torch.full((4,), 3e38)
    with pytest.raises(NonFiniteResult, match="weight"):
        weighted_sum(big, -big, 5.0)


def test_add_difference_weight_zero_is_exactly_a() -> None:
    a, b, c = rand(40, 9, seed=1), rand(40, 9, seed=2), rand(40, 9, seed=3)
    assert torch.equal(add_difference(a, b, c, 0.0), a)


def test_add_difference_equal_b_and_c_is_exactly_a() -> None:
    a, b = rand(40, 9, seed=1), rand(40, 9, seed=2)
    assert torch.equal(add_difference(a, b, b.clone(), 0.8), a)


def test_add_difference_known_value() -> None:
    a, b, c = torch.tensor([1.0, 1.0]), torch.tensor([5.0, 2.0]), torch.tensor([3.0, 4.0])
    assert torch.allclose(add_difference(a, b, c, 0.5), torch.tensor([2.0, 0.0]))
    assert torch.allclose(add_difference(a, b, c, 1.0), a + b - c)


def test_add_difference_does_not_modify_inputs() -> None:
    a, b, c = rand(8, seed=1), rand(8, seed=2), rand(8, seed=3)
    saved = [t.clone() for t in (a, b, c)]
    add_difference(a, b, c, 0.7)
    assert all(torch.equal(t, s) for t, s in zip((a, b, c), saved, strict=True))


@pytest.mark.parametrize("shape", [(), (1,), (0,), (3, 1, 2, 1, 1, 1, 2)])
def test_add_difference_odd_shapes(shape: tuple[int, ...]) -> None:
    a, b, c = rand(*shape, seed=1), rand(*shape, seed=2), rand(*shape, seed=3)
    assert add_difference(a, b, c, 0.5).shape == shape


def test_add_difference_shape_mismatch_names_the_input() -> None:
    with pytest.raises(ShapeMismatch, match="C"):
        add_difference(rand(2), rand(2), rand(3), 0.5)


@pytest.mark.parametrize("weight", BAD_WEIGHTS)
def test_add_difference_refuses_a_non_finite_weight(weight: float) -> None:
    with pytest.raises(InvalidMethodWeight):
        add_difference(rand(2), rand(2), rand(2), weight)


def test_add_difference_overflow_raises() -> None:
    big = torch.full((2,), 3e38)
    with pytest.raises(NonFiniteResult):
        add_difference(big, big, -big, 1.0)
