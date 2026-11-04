"""M1.6: the cosine methods: tensor_similarity, cosine_range, cosine_ratio, cosine_a, cosine_b."""

import dataclasses
import math

import pytest
import torch

import anima_merger.core.methods as methods_module
from anima_merger.core.methods import (
    CosineRange,
    EmptySimilarities,
    InvalidMethodWeight,
    NonFiniteResult,
    ShapeMismatch,
    cosine_a,
    cosine_b,
    cosine_range,
    cosine_ratio,
    tensor_similarity,
)
from tests.unit.methods_helpers import rand

RANGE = CosineRange(low=0.2, high=0.8)


def test_similarity_of_identical_tensors_is_exactly_one() -> None:
    a = rand(1000, seed=1)
    assert tensor_similarity(a, a.clone()) == 1.0


def test_similarity_known_values() -> None:
    a = torch.tensor([1.0, 0.0])
    assert tensor_similarity(a, torch.tensor([0.0, 5.0])) == 0.0
    assert tensor_similarity(a, -a) == -1.0
    assert tensor_similarity(a, torch.tensor([1.0, 1.0])) == pytest.approx(math.sqrt(0.5))


def test_similarity_is_scale_free_and_symmetric() -> None:
    a, b = rand(50, seed=1), rand(50, seed=2)
    assert tensor_similarity(a, b) == pytest.approx(tensor_similarity(b * 7, a))


def test_similarity_of_zero_tensors() -> None:
    # Two zero tensors are identical (1.0); with a single zero tensor there is no direction to
    # compare, so the answer is 0.0 (neither similar nor opposite).
    zero, a = torch.zeros(5), rand(5, seed=1)
    assert tensor_similarity(zero, zero.clone()) == 1.0
    assert tensor_similarity(zero, a) == 0.0
    assert tensor_similarity(a, zero) == 0.0


def test_similarity_is_clamped_when_the_dot_exceeds_the_norm_product(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sums = iter([1.0, 1.0, 1.0 + 1e-9, 1.0, 1.0, -1.0 - 1e-9])  # two calls: |a|^2 |b|^2 a.b
    monkeypatch.setattr(methods_module, "_dot64", lambda x, y: next(sums))
    a, b = rand(4, seed=1), rand(4, seed=2)
    assert tensor_similarity(a, b) == 1.0
    assert tensor_similarity(a, b) == -1.0


def test_similarity_of_a_large_nearly_parallel_pair_is_at_most_one() -> None:
    a = rand(4_000_000, seed=1)
    value = tensor_similarity(a, a * (1.0 + 2e-7))
    assert value == pytest.approx(1.0, abs=1e-9)
    assert value <= 1.0


@pytest.mark.parametrize("shape", [(), (1,), (0,), (2, 1, 2, 1, 2, 1, 2)])
def test_similarity_odd_shapes(shape: tuple[int, ...]) -> None:
    value = tensor_similarity(rand(*shape, seed=1), rand(*shape, seed=2))
    assert -1.0 <= value <= 1.0


def test_similarity_shape_mismatch_and_non_finite_input() -> None:
    with pytest.raises(ShapeMismatch):
        tensor_similarity(rand(2), rand(3))
    with pytest.raises(NonFiniteResult):
        tensor_similarity(torch.tensor([math.nan, 1.0]), torch.tensor([1.0, 1.0]))


def test_range_is_min_and_max_after_dropping_one_percent_on_each_side() -> None:
    values = [i / 1000 for i in range(1000)]  # 0.000 ... 0.999, 10 dropped at each end
    result = cosine_range(values)
    assert result.low == pytest.approx(0.010)
    assert result.high == pytest.approx(0.989)


def test_range_with_exactly_one_hundred_values_drops_one_each_side() -> None:
    result = cosine_range([i / 100 for i in range(100)])
    assert (result.low, result.high) == (0.01, 0.98)


def test_range_with_fewer_than_one_hundred_values_drops_nothing() -> None:
    result = cosine_range([0.9, 0.1, 0.5, 0.99])
    assert (result.low, result.high) == (0.1, 0.99)


def test_range_does_not_depend_on_the_order_of_the_input() -> None:
    values = [(i * 37 % 200) / 200 for i in range(200)]
    assert cosine_range(values) == cosine_range(sorted(values))
    assert cosine_range(values) == cosine_range(list(reversed(values)))


def test_range_trim_is_adjustable_and_validated() -> None:
    values = [float(i) for i in range(10)]
    assert cosine_range(values, trim=0.2) == CosineRange(low=2.0, high=7.0)
    assert cosine_range(values, trim=0.0) == CosineRange(low=0.0, high=9.0)
    for bad in (-0.1, 0.5, 1.0, math.nan):
        with pytest.raises(ValueError, match="trim"):
            cosine_range(values, trim=bad)


def test_range_of_one_value_and_of_a_generator() -> None:
    assert cosine_range([0.4]) == CosineRange(low=0.4, high=0.4)
    assert cosine_range(x / 10 for x in (3, 1, 2)) == CosineRange(low=0.1, high=0.3)


def test_range_refuses_empty_and_non_finite_input() -> None:
    with pytest.raises(EmptySimilarities, match="similarit"):
        cosine_range([])
    with pytest.raises(NonFiniteResult):
        cosine_range([0.1, math.nan])


def test_cosine_range_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        RANGE.low = 0.0  # type: ignore[misc]


def test_ratio_is_zero_for_the_most_similar_and_one_for_the_most_different() -> None:
    assert cosine_ratio(0.8, RANGE) == 0.0
    assert cosine_ratio(0.2, RANGE) == 1.0
    assert cosine_ratio(0.5, RANGE) == pytest.approx(0.5)


def test_ratio_is_clamped_outside_the_range() -> None:
    assert cosine_ratio(0.99, RANGE) == 0.0
    assert cosine_ratio(-1.0, RANGE) == 1.0


def test_ratio_decreases_as_similarity_grows() -> None:
    sims = [-1.0, 0.0, 0.2, 0.3, 0.5, 0.79, 0.8, 1.0]
    ratios = [cosine_ratio(s, RANGE) for s in sims]
    assert ratios == sorted(ratios, reverse=True)
    assert all(0.0 <= r <= 1.0 for r in ratios)


def test_collapsed_range_still_sends_the_outlier_to_b() -> None:
    # 300 identical tensors and one very different: the trim drops the outlier, the range
    # collapses to 1.0, and the outlier must still be the one that takes B.
    collapsed = cosine_range([1.0] * 300 + [0.2])
    assert collapsed == CosineRange(low=1.0, high=1.0)
    assert cosine_ratio(0.2, collapsed) == 1.0
    assert cosine_ratio(1.0, collapsed) == 0.0
    assert cosine_ratio(1.0000001, collapsed) == 0.0


@pytest.mark.parametrize("span", [0.0, 1e-12])
def test_k_is_continuous_when_the_range_collapses(span: float) -> None:
    narrow = CosineRange(low=0.5 - span, high=0.5)
    assert cosine_ratio(0.5, narrow) == 0.0
    assert cosine_ratio(0.4, narrow) == 1.0
    assert cosine_ratio(0.9, narrow) == 0.0
    assert cosine_ratio(0.5 - span, narrow) == (1.0 if span else 0.0)


def test_collapsed_range_outlier_in_cosine_a_and_cosine_b() -> None:
    a, b = rand(20, seed=1), rand(20, seed=2)
    flat = CosineRange(low=1.0, high=1.0)
    assert torch.allclose(cosine_a(a, b, 0.2, flat, 1.0), b, atol=1e-6)  # outlier takes B
    assert torch.equal(cosine_a(a, b, 1.0, flat, 1.0), a)  # like the others: keep A
    assert torch.equal(cosine_b(a, b, 0.2, flat, 1.0), a)  # outlier keeps A with B as reference
    assert torch.allclose(cosine_b(a, b, 1.0, flat, 1.0), b, atol=1e-6)


def test_ratio_refuses_a_non_finite_similarity() -> None:
    with pytest.raises(NonFiniteResult):
        cosine_ratio(math.nan, RANGE)


def test_cosine_a_weight_zero_is_exactly_a() -> None:
    a, b = rand(40, 9, seed=1), rand(40, 9, seed=2)
    assert torch.equal(cosine_a(a, b, 0.3, RANGE, 0.0), a)
    assert torch.equal(cosine_b(a, b, 0.3, RANGE, 0.0), a)


def test_cosine_a_weight_one_is_the_automatic_result() -> None:
    # k = 0.5; auto = A + k * (B - A), A as the reference.
    a, b = rand(40, seed=1), rand(40, seed=2)
    assert torch.allclose(cosine_a(a, b, 0.5, RANGE, 1.0), a + 0.5 * (b - a), atol=1e-6)


def test_cosine_b_weight_one_is_the_automatic_result() -> None:
    # k = 0.5; auto = B + k * (A - B), B as the reference.
    a, b = rand(40, seed=1), rand(40, seed=2)
    assert torch.allclose(cosine_b(a, b, 0.5, RANGE, 1.0), b + 0.5 * (a - b), atol=1e-6)


def test_the_most_similar_tensor_keeps_a_in_cosine_a_and_takes_b_in_cosine_b() -> None:
    a, b = rand(20, seed=1), rand(20, seed=2)
    assert torch.equal(cosine_a(a, b, RANGE.high, RANGE, 1.0), a)
    assert torch.allclose(cosine_b(a, b, RANGE.high, RANGE, 1.0), b, atol=1e-6)


def test_the_most_different_tensor_takes_b_in_cosine_a_and_keeps_a_in_cosine_b() -> None:
    a, b = rand(20, seed=1), rand(20, seed=2)
    assert torch.allclose(cosine_a(a, b, RANGE.low, RANGE, 1.0), b, atol=1e-6)
    assert torch.allclose(cosine_b(a, b, RANGE.low, RANGE, 1.0), a, atol=1e-6)


def test_the_weight_scales_the_step_from_a() -> None:
    a, b = rand(20, seed=1), rand(20, seed=2)
    for method in (cosine_a, cosine_b):
        full = method(a, b, 0.4, RANGE, 1.0) - a
        assert torch.allclose(method(a, b, 0.4, RANGE, 0.25) - a, full * 0.25, atol=1e-6)


def test_identical_inputs_give_a() -> None:
    a = rand(20, seed=1)
    assert torch.allclose(cosine_a(a, a.clone(), 0.4, RANGE, 0.7), a, atol=1e-6)
    assert torch.allclose(cosine_b(a, a.clone(), 0.4, RANGE, 0.7), a, atol=1e-6)


@pytest.mark.parametrize("method", [cosine_a, cosine_b])
@pytest.mark.parametrize("shape", [(), (1,), (0,), (2, 1, 2, 1, 2, 1, 2)])
def test_odd_shapes_inputs_untouched_and_new_result(method, shape: tuple[int, ...]) -> None:  # type: ignore[no-untyped-def]
    a, b = rand(*shape, seed=1), rand(*shape, seed=2)
    a0, b0 = a.clone(), b.clone()
    result = method(a, b, 0.4, RANGE, 0.5)
    assert result.shape == shape
    assert result.data_ptr() not in (a.data_ptr(), b.data_ptr()) or shape == (0,)
    assert torch.equal(a, a0)
    assert torch.equal(b, b0)


def test_errors_for_shape_weight_and_overflow() -> None:
    for method in (cosine_a, cosine_b):
        with pytest.raises(ShapeMismatch):
            method(rand(2), rand(3), 0.4, RANGE, 0.5)
        with pytest.raises(InvalidMethodWeight):
            method(rand(2), rand(2), 0.4, RANGE, math.nan)
    big = torch.full((2,), 3e38)
    with pytest.raises(NonFiniteResult):
        cosine_a(big, -big, RANGE.low, RANGE, 5.0)


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_range_with_trim_just_below_one_half_keeps_at_least_one_value(count: int) -> None:
    values = [float(i) for i in range(count)]
    result = cosine_range(values, trim=0.4999999999)
    assert result.low in values
    assert result.high in values
    assert result.low <= result.high


def test_range_count_dropped_is_exact_for_decimal_trims() -> None:
    # 0.29 * 100 is 28.999999999999996 in float arithmetic: the count must still be 29.
    result = cosine_range([float(i) for i in range(100)], trim=0.29)
    assert (result.low, result.high) == (29.0, 70.0)
