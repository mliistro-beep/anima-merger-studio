"""M1.6: slerp over the whole flattened tensor, with the fallbacks to the weighted sum."""

import math

import pytest
import torch

import anima_merger.core.methods as methods_module
from anima_merger.core.methods import (
    SLERP_MIN_SIN,
    InvalidMethodWeight,
    NonFiniteResult,
    ShapeMismatch,
    slerp,
    weighted_sum,
)
from tests.unit.methods_helpers import rand


def angle_pair(omega: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Two unit vectors with exactly the angle omega between them."""
    a = torch.tensor([1.0, 0.0], dtype=torch.float64)
    b = torch.tensor([math.cos(omega), math.sin(omega)], dtype=torch.float64)
    return a.float(), b.float()


def test_weight_zero_is_exactly_a_and_weight_one_exactly_b() -> None:
    a, b = rand(32, 17, seed=1), rand(32, 17, seed=2)
    assert torch.equal(slerp(a, b, 0.0), a)
    assert torch.equal(slerp(a, b, 1.0), b)


def test_orthogonal_unit_vectors_at_one_half_give_the_diagonal() -> None:
    a, b = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    expected = torch.full((2,), math.sqrt(0.5))
    assert torch.allclose(slerp(a, b, 0.5), expected, atol=1e-6)


def test_norms_are_interpolated_linearly() -> None:
    a, b = torch.tensor([2.0, 0.0]), torch.tensor([0.0, 4.0])
    result = slerp(a, b, 0.5)
    assert float(result.norm()) == pytest.approx(3.0, rel=1e-6)
    assert torch.allclose(result, torch.full((2,), 3 / math.sqrt(2)), atol=1e-5)


def test_the_whole_flattened_tensor_is_one_vector() -> None:
    a, b = rand(6, 5, seed=3), rand(6, 5, seed=4)
    flat = slerp(a.flatten(), b.flatten(), 0.3)
    assert torch.equal(slerp(a, b, 0.3), flat.reshape(6, 5))


def test_weights_outside_zero_one_extrapolate_and_stay_finite() -> None:
    a, b = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    assert torch.allclose(
        slerp(a, b, 1.5), torch.tensor([-math.sqrt(0.5), math.sqrt(0.5)]), atol=1e-6
    )
    x, y = rand(20, seed=5), rand(20, seed=6)
    for weight in (-0.5, 1.5, 3.0, -2.0):
        assert bool(torch.isfinite(slerp(x, y, weight)).all())


def test_zero_norm_falls_back_to_the_weighted_sum() -> None:
    a, zero = rand(10, seed=1), torch.zeros(10)
    assert torch.equal(slerp(a, zero, 0.4), weighted_sum(a, zero, 0.4))
    assert torch.equal(slerp(zero, a, 0.4), weighted_sum(zero, a, 0.4))
    assert torch.equal(slerp(zero, zero.clone(), 0.4), zero)


def test_identical_and_parallel_tensors_fall_back_to_the_weighted_sum() -> None:
    a = rand(30, seed=1)
    assert torch.equal(slerp(a, a.clone(), 0.3), weighted_sum(a, a, 0.3))
    assert torch.equal(slerp(a, a * 3.0, 0.3), weighted_sum(a, a * 3.0, 0.3))


def test_opposite_tensors_are_finite_and_follow_the_straight_line() -> None:
    # No unique great circle exists between opposite vectors: the weighted sum is used, so the
    # middle point is the zero vector.
    a = rand(30, seed=1)
    result = slerp(a, -a, 0.5)
    assert bool(torch.isfinite(result).all())
    assert torch.equal(result, weighted_sum(a, -a, 0.5))
    assert float(result.abs().max()) == 0.0


def test_the_threshold_separates_the_fallback_from_the_real_slerp() -> None:
    below = angle_pair(SLERP_MIN_SIN / 2)
    above = angle_pair(SLERP_MIN_SIN * 4)
    assert torch.equal(slerp(*below, 0.5), weighted_sum(*below, 0.5))
    assert not torch.equal(slerp(*above, 0.5), weighted_sum(*above, 0.5))


def test_a_float64_dot_above_the_norm_product_is_clamped_not_a_domain_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Rounding can put the dot product a hair above |a| * |b| (a float32 sum gave cosine 1.0009
    # on real tensors); acos of that would fail. The sums are faked here so it is certain.
    sums = iter([1.0, 1.0, 1.0 + 1e-9])  # |a|^2, |b|^2, a.b
    monkeypatch.setattr(methods_module, "_dot64", lambda x, y: next(sums))
    a, b = rand(4, seed=1), rand(4, seed=2)
    assert torch.equal(slerp(a, b, 0.5), weighted_sum(a, b, 0.5))


def test_a_large_float32_pair_with_cosine_near_one_is_finite() -> None:
    a = rand(4_000_000, seed=1)
    b = a * (1.0 + 2e-7)
    result = slerp(a, b, 0.5)
    assert bool(torch.isfinite(result).all())
    assert torch.allclose(result, weighted_sum(a, b, 0.5), rtol=1e-5)


def test_close_models_give_nearly_the_weighted_sum() -> None:
    # Cosine about 0.9999, as measured on the real base and aesthetic pair.
    a = rand(20_000, seed=1)
    b = a + rand(20_000, seed=2) * 0.0141
    s, w = slerp(a, b, 0.5), weighted_sum(a, b, 0.5)
    assert float((s - w).norm() / w.norm()) < 1e-3
    assert not torch.equal(s, w)


@pytest.mark.parametrize("shape", [(), (1,), (0,), (0, 3), (2, 1, 2, 1, 2, 1, 3)])
def test_odd_shapes(shape: tuple[int, ...]) -> None:
    a, b = rand(*shape, seed=1), rand(*shape, seed=2)
    result = slerp(a, b, 0.5)
    assert result.shape == shape
    assert bool(torch.isfinite(result).all())
    assert torch.equal(slerp(a, b, 0.0), a)
    assert torch.equal(slerp(a, b, 1.0), b)


def test_inputs_are_not_modified_and_the_result_is_new() -> None:
    a, b = rand(16, seed=1), rand(16, seed=2)
    a0, b0 = a.clone(), b.clone()
    for weight in (0.0, 0.3, 1.0):
        result = slerp(a, b, weight)
        assert result.data_ptr() not in (a.data_ptr(), b.data_ptr())
    assert torch.equal(a, a0)
    assert torch.equal(b, b0)


def test_half_precision_inputs_give_float32() -> None:
    a, b = rand(16, seed=1).to(torch.bfloat16), rand(16, seed=2).to(torch.bfloat16)
    assert slerp(a, b, 0.5).dtype == torch.float32


def test_shape_mismatch_and_non_finite_weight() -> None:
    with pytest.raises(ShapeMismatch):
        slerp(rand(2), rand(3), 0.5)
    with pytest.raises(InvalidMethodWeight):
        slerp(rand(2), rand(2), math.nan)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_input_is_refused_by_name_not_by_accident(bad: float) -> None:
    clean = rand(6, seed=1)
    damaged = rand(6, seed=2)
    damaged[3] = bad
    for first, second in ((damaged, clean), (clean, damaged)):
        with pytest.raises(NonFiniteResult, match="damaged source"):
            slerp(first, second, 0.5)


def test_a_huge_norm_ratio_that_overflows_a_coefficient_is_an_honest_error() -> None:
    # |B| / |A| is about 1e70: the coefficient of A does not fit in float32, so slerp refuses
    # and says why, instead of reporting a generic NaN.
    a = torch.tensor([1e-40, 0.0])
    b = torch.tensor([0.0, 1e30])
    with pytest.raises(NonFiniteResult, match="differ too much in size"):
        slerp(a, b, 0.5)
