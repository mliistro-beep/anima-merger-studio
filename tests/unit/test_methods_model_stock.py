"""M1.6: Model Stock (arXiv 2403.19522): t = k * cos / (1 + (k - 1) * cos)."""

import math

import pytest
import torch

from anima_merger.core.methods import (
    InvalidMethodWeight,
    NonFiniteResult,
    ShapeMismatch,
    TooFewModels,
    model_stock,
    model_stock_ratio,
)
from tests.unit.methods_helpers import rand

ANCHOR = torch.zeros(4)
# Offsets from the zero anchor; each pair has dot 1 and squared norms 2, so every cosine is 0.5.
D1 = torch.tensor([1.0, 1.0, 0.0, 0.0])
D2 = torch.tensor([0.0, 1.0, 1.0, 0.0])
D3 = torch.tensor([1.0, 0.0, 1.0, 0.0])


def test_two_others_with_cosine_one_half_give_t_two_thirds() -> None:
    # k = 2, cos = 0.5: t = 2 * 0.5 / (1 + 1 * 0.5) = 1 / 1.5 = 2/3.
    assert model_stock_ratio(ANCHOR, [D1, D2]) == pytest.approx(2 / 3)
    # mean(others) = (0.5, 1, 0.5, 0): result = 2/3 * mean at w = 1.
    expected = torch.tensor([0.5, 1.0, 0.5, 0.0]) * (2 / 3)
    assert torch.allclose(model_stock(ANCHOR, [D1, D2], 1.0), expected, atol=1e-6)


def test_three_others_with_cosine_one_half_give_t_three_quarters() -> None:
    # k = 3, cos = 0.5: t = 3 * 0.5 / (1 + 2 * 0.5) = 1.5 / 2 = 0.75.
    assert model_stock_ratio(ANCHOR, [D1, D2, D3]) == pytest.approx(0.75)
    # mean = (2/3, 2/3, 2/3, 0); result = 0.75 * mean = (0.5, 0.5, 0.5, 0); w = 0.5 halves it.
    result = model_stock(ANCHOR, [D1, D2, D3], 0.5)
    assert torch.allclose(result, torch.tensor([0.25, 0.25, 0.25, 0.0]), atol=1e-6)


def test_the_cosine_is_the_mean_of_the_pairwise_cosines() -> None:
    # Offsets (1,1,0,0), (0,1,1,0) and (1,0,1,1): cos(d1,d2) = 1/2, and the third has squared
    # norm 3 with dot 1 against each of the others, so cos(d1,d3) = cos(d2,d3) = 1/sqrt(6).
    # Mean c = (1/2 + 2/sqrt(6)) / 3; k = 3: t = 3c / (1 + 2c).
    d3 = torch.tensor([1.0, 0.0, 1.0, 1.0])
    c = (0.5 + 2 / math.sqrt(6)) / 3
    assert model_stock_ratio(ANCHOR, [D1, D2, d3]) == pytest.approx(3 * c / (1 + 2 * c))


def test_pairwise_cosines_that_cancel_out_give_zero() -> None:
    # (d1,d2) = 0.5, (d1,d3) = 0, (d2,d3) = -0.5: the mean is 0, so t = 0.
    d3 = torch.tensor([1.0, -1.0, 0.0, 0.0])
    assert model_stock_ratio(ANCHOR, [D1, D2, d3]) == 0.0


def test_t_is_between_zero_and_one_for_any_positive_cosine() -> None:
    for seed in range(20):
        anchor = rand(30, seed=seed)
        others = [
            anchor + rand(30, seed=100 + seed + i) + 0.8 * rand(30, seed=500 + seed)
            for i in range(1, 4)
        ]
        assert 0.0 < model_stock_ratio(anchor, others) <= 1.0


def test_identical_offsets_give_t_one_and_the_mean() -> None:
    anchor = rand(20, seed=1)
    other = anchor + rand(20, seed=2)
    assert model_stock_ratio(anchor, [other, other.clone()]) == pytest.approx(1.0)
    assert torch.allclose(model_stock(anchor, [other, other.clone()], 1.0), other, atol=1e-6)


def test_negative_or_zero_cosine_keeps_the_anchor() -> None:
    anchor = rand(12, seed=1)
    opposite = [anchor + D1.repeat(3), anchor - D1.repeat(3)]
    assert model_stock_ratio(anchor, opposite) == 0.0
    assert torch.equal(model_stock(anchor, opposite, 1.0), anchor)
    orthogonal = [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]
    assert model_stock_ratio(torch.zeros(2), orthogonal) == 0.0


def test_an_offset_with_zero_norm_keeps_the_anchor() -> None:
    anchor = rand(12, seed=1)
    others = [anchor.clone(), anchor + rand(12, seed=2), anchor + rand(12, seed=3)]
    assert model_stock_ratio(anchor, others) == 0.0
    assert torch.equal(model_stock(anchor, others, 1.0), anchor)


def test_weight_zero_is_exactly_the_anchor() -> None:
    anchor = rand(40, 7, seed=1)
    others = [anchor + rand(40, 7, seed=2), anchor + rand(40, 7, seed=3)]
    assert torch.equal(model_stock(anchor, others, 0.0), anchor)


def test_weight_scales_the_step_linearly() -> None:
    anchor = rand(40, seed=1)
    others = [anchor + rand(40, seed=2) + 1.0, anchor + rand(40, seed=3) + 1.0]
    full = model_stock(anchor, others, 1.0) - anchor
    half = model_stock(anchor, others, 0.5) - anchor
    assert float(full.abs().max()) > 0.1  # a real step, so the comparison is not vacuous
    assert torch.allclose(half, full * 0.5, atol=1e-6)


def test_identical_models_give_the_anchor() -> None:
    anchor = rand(10, seed=1)
    assert torch.equal(model_stock(anchor, [anchor.clone(), anchor.clone()], 1.0), anchor)


@pytest.mark.parametrize("shape", [(), (1,), (0,), (2, 1, 2, 1, 2, 1, 2)])
def test_odd_shapes(shape: tuple[int, ...]) -> None:
    anchor = rand(*shape, seed=1)
    others = [rand(*shape, seed=2), rand(*shape, seed=3)]
    result = model_stock(anchor, others, 0.7)
    assert result.shape == shape
    assert bool(torch.isfinite(result).all())


@pytest.mark.parametrize("count", [0, 1])
def test_fewer_than_two_others_is_refused(count: int) -> None:
    with pytest.raises(TooFewModels, match="two"):
        model_stock(ANCHOR, [D1][:count], 1.0)
    with pytest.raises(TooFewModels):
        model_stock_ratio(ANCHOR, [D1][:count])


def test_inputs_are_not_modified_and_the_result_is_new() -> None:
    anchor = rand(10, seed=1)
    others = [rand(10, seed=2), rand(10, seed=3)]
    saved = [t.clone() for t in (anchor, *others)]
    for weight in (0.0, 1.0):
        result = model_stock(anchor, others, weight)
        assert result.data_ptr() not in {t.data_ptr() for t in (anchor, *others)}
    assert all(torch.equal(t, s) for t, s in zip((anchor, *others), saved, strict=True))


def test_float32_rounding_cannot_push_t_above_one() -> None:
    anchor = rand(2_000_000, seed=1)
    other = anchor + rand(2_000_000, seed=2)
    assert model_stock_ratio(anchor, [other, other * 1.0]) == pytest.approx(1.0, abs=1e-12)


def test_shape_mismatch_and_weight_errors() -> None:
    with pytest.raises(ShapeMismatch, match="other 2"):
        model_stock(ANCHOR, [D1, torch.zeros(3)], 1.0)
    with pytest.raises(InvalidMethodWeight):
        model_stock(ANCHOR, [D1, D2], math.inf)


def test_overflow_raises() -> None:
    big = torch.full((4,), 3e38)
    with pytest.raises(NonFiniteResult):
        model_stock(-big, [big, big * 0.99], 50.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_input_is_an_error_not_a_ratio_of_one(bad: float) -> None:
    damaged = torch.tensor([1.0, bad, 0.0, 1.0])
    for others in ([D1, damaged], [damaged, D2], [D1, D2, damaged]):
        with pytest.raises(NonFiniteResult, match="damaged"):
            model_stock_ratio(ANCHOR, others)
        with pytest.raises(NonFiniteResult, match="damaged"):
            model_stock(ANCHOR, others, 0.5)
    with pytest.raises(NonFiniteResult, match="damaged"):
        model_stock_ratio(damaged, [D1, D2])


def test_the_non_finite_message_names_a_damaged_source_and_a_too_large_weight() -> None:
    with pytest.raises(NonFiniteResult) as caught:
        model_stock_ratio(ANCHOR, [D1, torch.tensor([math.nan, 0.0, 0.0, 0.0])])
    assert "damaged source" in str(caught.value)
    assert "weight" in str(caught.value)
