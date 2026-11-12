"""The math of one module: concatenation and the truncated SVD, against dense float64 sums."""

import pytest
import torch

from anima_merger.core.lora_delta_errors import InvalidDeltaValue, InvalidLoraFactors
from anima_merger.core.lora_merge_factors import (
    Part,
    concat_factors,
    core_singular_values,
    svd_factors,
    update_energy,
)

OUT, IN = 12, 9


def part(rank: int, factor: float, seed: int) -> Part:
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(rank, IN, generator=generator),
        torch.randn(OUT, rank, generator=generator),
        factor,
    )


def dense(parts: list[Part]) -> torch.Tensor:
    return sum(
        (f * (up.double() @ down.double()) for down, up, f in parts), torch.zeros(OUT, IN).double()
    )


def close(got: torch.Tensor, want: torch.Tensor, rtol: float = 1e-5) -> bool:
    return float((got.double() - want).abs().max()) <= rtol * float(want.abs().max())


def test_concat_equals_the_sum_of_the_scaled_updates() -> None:
    parts = [part(2, 0.5, 1), part(3, -1.25, 2), part(1, 2.0, 3)]
    down, up = concat_factors(parts)
    assert down.shape == (6, IN) and up.shape == (OUT, 6)
    assert close(up.double() @ down.double(), dense(parts))


def test_concat_does_not_change_its_inputs() -> None:
    parts = [part(2, 3.0, 1)]
    before = parts[0][1].clone()
    concat_factors(parts)
    assert torch.equal(parts[0][1], before)


def test_a_negative_factor_subtracts() -> None:
    first = part(2, 1.0, 1)
    down, up = concat_factors([first, (first[0], first[1], -1.0)])
    assert float((up @ down).abs().max()) < 1e-6  # float32 rounding of the product


@pytest.mark.parametrize("rank", [1, 3, 5, 7])
def test_svd_at_full_rank_equals_the_sum(rank: int) -> None:
    parts = [part(rank, 0.7, 1), part(2, -0.4, 2)]
    full = min(rank + 2, OUT, IN)
    result = svd_factors(parts, full)
    assert result.down.shape == (full, IN) and result.up.shape == (OUT, full)
    assert close(result.up.double() @ result.down.double(), dense(parts), 1e-4)
    assert result.kept == pytest.approx(result.total, rel=1e-9)


def test_svd_at_a_lower_rank_is_the_best_approximation_and_reports_its_energy() -> None:
    parts = [part(4, 1.0, 1), part(3, 0.5, 2)]
    target = dense(parts)
    singular = torch.linalg.svdvals(target)
    for rank in (1, 2, 4):
        result = svd_factors(parts, rank)
        approx = result.up.double() @ result.down.double()
        assert float((target - approx).norm()) == pytest.approx(
            float(singular[rank:].norm()), rel=1e-4
        )
        assert result.total == pytest.approx(float(target.norm() ** 2), rel=1e-6)
        assert result.kept == pytest.approx(float((singular[:rank] ** 2).sum()), rel=1e-6)


def test_the_singular_values_are_shared_evenly_between_up_and_down() -> None:
    result = svd_factors([part(3, 1.0, 1)], 3)
    assert torch.allclose(result.up.norm(dim=0), result.down.norm(dim=1), rtol=1e-4)


def test_energy_without_the_factors_matches_the_factors() -> None:
    parts = [part(4, 1.0, 1), part(3, 0.5, 2)]
    result = svd_factors(parts, 3)
    kept, total, reference = update_energy(parts, 3, truncated=True)
    assert (kept, total) == pytest.approx((result.kept, result.total), rel=1e-9)
    full_kept, full_total, full_reference = update_energy(parts, 7, truncated=False)
    assert full_kept == full_total == pytest.approx(result.total, rel=1e-6)
    assert reference == full_reference


def test_the_reference_energy_is_the_sum_of_the_energies_of_the_parts() -> None:
    parts = [part(4, 1.0, 1), part(3, -0.5, 2)]
    want = sum(float(dense([p]).norm() ** 2) for p in parts)
    assert update_energy(parts, 3, truncated=True)[2] == pytest.approx(want, rel=1e-5)
    assert update_energy(parts, 7, truncated=False)[2] == pytest.approx(want, rel=1e-5)


def test_a_sum_that_cancels_has_no_energy() -> None:
    first = part(2, 1.0, 1)
    parts = [first, (first[0], first[1], -1.0)]
    result = svd_factors(parts, 2)
    assert result.total < 1e-10
    kept, total, reference = update_energy(parts, 2, truncated=True)
    assert total < 1e-10 * reference and reference > 0


def test_a_rank_deficient_sum_keeps_all_of_its_energy_in_fewer_values() -> None:
    first = part(1, 1.0, 1)
    parts = [first, (first[0], first[1], 2.0)]  # rank 1 whatever the number of parts
    result = svd_factors(parts, 2)
    assert result.kept == pytest.approx(result.total, rel=1e-9)
    assert close(result.up.double() @ result.down.double(), dense(parts), 1e-4)


def test_a_tall_rank_larger_than_the_sizes_is_handled() -> None:
    wide = [part(OUT + 3, 1.0, 1)]  # more rank than the update can hold
    result = svd_factors(wide, min(OUT, IN))
    assert close(result.up.double() @ result.down.double(), dense(wide), 1e-4)


def test_factors_too_large_for_float32_are_refused() -> None:
    down, up, _ = part(2, 1.0, 1)
    with pytest.raises(InvalidDeltaValue, match="too large") as error:
        concat_factors([(down, up, 1e300)])
    assert "very large strength or block weight" in str(error.value)
    assert "Only if" in str(error.value) and "damaged" in str(error.value)


def test_a_factor_that_overflows_only_in_the_product_is_refused() -> None:
    down, up, _ = part(2, 1.0, 1)
    concat_factors([(down, up, 1e30)])  # large but still finite in float32
    with pytest.raises(InvalidDeltaValue, match="too large"):
        concat_factors([(down, up, 3e38)])  # any value of up past 1.13 overflows


def test_factors_that_are_not_a_pair_of_matrices_are_refused() -> None:
    with pytest.raises(InvalidLoraFactors):
        concat_factors([(torch.zeros(2, IN), torch.zeros(OUT, 3), 1.0)])


def test_the_singular_values_of_the_product_come_without_building_it() -> None:
    down, up, _ = part(4, 1.0, seed=7)
    got = core_singular_values(down, up)
    want = torch.linalg.svdvals(up.double() @ down.double())[:4]  # the rest is zero (rank 4)
    assert got.shape == want.shape
    assert got.dtype == torch.float64
    assert close(got, want, rtol=1e-5)


def test_the_singular_values_are_in_descending_order_and_as_many_as_the_rank() -> None:
    down, up, _ = part(3, 1.0, seed=8)
    got = core_singular_values(down, up)
    assert got.shape == (3,)
    assert bool((got[:-1] >= got[1:]).all())


def test_the_singular_values_of_an_all_zero_update_are_zero() -> None:
    got = core_singular_values(torch.zeros(2, IN), torch.zeros(OUT, 2))
    assert got.shape == (2,) and float(got.abs().sum()) == 0.0
