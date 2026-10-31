"""delta_energy: the squared Frobenius norm of scale * up @ down without building the product."""

import math

import pytest
import torch

from anima_merger.core.blockmap import InvalidFactors, delta_energy


def reference(down: torch.Tensor, up: torch.Tensor, scale: float) -> float:
    return float(torch.linalg.norm(scale * (up.double() @ down.double())) ** 2)


@pytest.mark.parametrize(("rank", "out", "inn"), [(1, 5, 7), (4, 16, 9), (32, 40, 24), (3, 6, 6)])
def test_matches_the_explicit_product(rank: int, out: int, inn: int) -> None:
    generator = torch.Generator().manual_seed(rank)
    down = torch.randn(rank, inn, generator=generator, dtype=torch.float64).float()
    up = torch.randn(out, rank, generator=generator, dtype=torch.float64).float()
    assert math.isclose(delta_energy(down, up, 0.75), reference(down, up, 0.75), rel_tol=1e-9)


def test_a_zero_up_matrix_gives_zero() -> None:
    assert delta_energy(torch.ones(2, 4), torch.zeros(3, 2), 1.0) == 0.0


def test_a_zero_scale_gives_zero() -> None:
    assert delta_energy(torch.ones(2, 4), torch.ones(3, 2), 0.0) == 0.0


def test_doubling_the_scale_multiplies_the_energy_by_four() -> None:
    down, up = torch.randn(4, 8), torch.randn(6, 4)
    assert math.isclose(delta_energy(down, up, 2.0), 4 * delta_energy(down, up, 1.0), rel_tol=1e-12)


def test_the_energy_is_never_negative_even_for_a_cancelling_update() -> None:
    down = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    up = torch.tensor([[1.0, -1.0], [1.0, -1.0]])
    assert delta_energy(down, up, 1.0) == 0.0


def test_float32_inputs_are_summed_in_float64() -> None:
    down = torch.full((1, 1), 1e-3)
    up = torch.full((1, 1), 1e3)
    assert delta_energy(down, up, 1.0) == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize(
    ("down", "up", "scale", "word"),
    [
        (torch.ones(2, 4), torch.ones(3, 3), 1.0, "rank"),
        (torch.ones(4), torch.ones(3, 4), 1.0, "matrices"),
        (torch.ones(2, 4), torch.ones(3), 1.0, "matrices"),
        (torch.ones(2, 4, 1), torch.ones(3, 2), 1.0, "matrices"),
        (torch.ones(2, 4), torch.ones(3, 2), -1.0, "scale"),
        (torch.ones(2, 4), torch.ones(3, 2), math.nan, "scale"),
        (torch.ones(2, 4), torch.ones(3, 2), math.inf, "scale"),
    ],
)
def test_bad_factors_raise_a_typed_error_that_says_what_to_do(
    down: torch.Tensor, up: torch.Tensor, scale: float, word: str
) -> None:
    with pytest.raises(InvalidFactors, match=word) as caught:
        delta_energy(down, up, scale)
    assert isinstance(caught.value, ValueError)
    assert "." in str(caught.value)
