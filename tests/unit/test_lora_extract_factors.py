"""The math of one extracted module: exact and randomized SVD, the rank rules, the factors."""

import pytest
import torch

from anima_merger.core import lora_extract_factors as factors_module
from anima_merger.core.lora_extract_factors import (
    OVERSAMPLE,
    decompose,
    make_factors,
    pick_rank,
)
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from tests.unit.lora_extract_helpers import fixed, max_error, rule, truncated


def with_spectrum(values: list[float], out: int = 64, inn: int = 48, seed: int = 0) -> torch.Tensor:
    """A float32 matrix whose singular values are exactly `values` (then zeros)."""
    generator = torch.Generator().manual_seed(seed)
    u = torch.linalg.qr(torch.randn(out, len(values), generator=generator, dtype=torch.float64)).Q
    v = torch.linalg.qr(torch.randn(inn, len(values), generator=generator, dtype=torch.float64)).Q
    product: torch.Tensor = ((u * torch.tensor(values, dtype=torch.float64)) @ v.T).float()
    return product


def test_a_small_matrix_is_solved_exactly_and_the_energy_is_the_squared_norm() -> None:
    delta = with_spectrum([5.0, 3.0, 2.0, 1.0], out=8, inn=6)
    found = decompose(delta, cap=4)  # 4 + the oversample is more than min(8, 6)
    assert found.exact
    reference = torch.linalg.svdvals(delta.double())
    assert torch.allclose(found.s, reference, rtol=1e-9, atol=1e-12)
    assert found.total == pytest.approx(float((delta.double() ** 2).sum()), rel=1e-12)
    assert found.kept(len(reference)) == pytest.approx(found.total, rel=1e-9)


def test_the_full_rank_factors_give_back_the_matrix() -> None:
    delta = with_spectrum([5.0, 3.0, 2.0, 1.0, 0.5, 0.25], out=8, inn=6)
    found = decompose(delta, cap=6)
    down, up = make_factors(found, 6)
    assert tuple(down.shape) == (6, 6) and tuple(up.shape) == (8, 6)
    assert max_error((up @ down).double(), delta.double()) < 1e-5


def test_the_factors_share_the_singular_values_evenly() -> None:
    delta = with_spectrum([4.0, 2.0, 1.0], out=12, inn=9)
    down, up = make_factors(decompose(delta, cap=3), 2)
    assert torch.allclose(up.square().sum(0), torch.tensor([4.0, 2.0]), rtol=1e-5)
    assert torch.allclose(down.square().sum(1), torch.tensor([4.0, 2.0]), rtol=1e-5)
    assert up.dtype == down.dtype == torch.float32


def test_a_big_matrix_uses_the_randomized_path_and_a_low_rank_one_is_found_whole() -> None:
    delta = with_spectrum([9.0, 6.0, 3.0], out=96, inn=80)
    found = decompose(delta, cap=4)
    assert not found.exact and found.cap == 4
    down, up = make_factors(found, 3)
    assert max_error((up @ down).double(), delta.double()) < 1e-5
    assert found.kept(3) == pytest.approx(found.total, rel=1e-5)


def test_the_randomized_top_values_are_close_to_the_exact_ones() -> None:
    values = [10.0 * 0.8**i for i in range(40)]  # a slowly decaying spectrum
    delta = with_spectrum(values, out=96, inn=80)
    found = decompose(delta, cap=8)
    assert not found.exact
    exact = torch.linalg.svdvals(delta.double())
    assert torch.allclose(found.s[:8], exact[:8], rtol=2e-3)
    assert found.kept(8) <= float((exact[:8] ** 2).sum()) * (1 + 1e-6)  # never above the best


def test_the_randomized_error_is_exactly_the_energy_not_kept() -> None:
    values = [10.0 * 0.8**i for i in range(40)]
    delta = with_spectrum(values, out=96, inn=80, seed=3)
    found = decompose(delta, cap=6)
    down, up = make_factors(found, 6)
    error = float(((delta.double() - (up @ down).double()) ** 2).sum())
    assert error == pytest.approx(found.total - found.kept(6), rel=1e-4)
    best = truncated(delta, 6)
    assert error >= float(((delta.double() - best) ** 2).sum()) * (1 - 1e-6)


def test_the_decomposition_is_deterministic_and_leaves_the_global_generator_alone() -> None:
    delta = with_spectrum([9.0, 6.0, 3.0, 1.0], out=96, inn=80)
    torch.manual_seed(7)
    first = decompose(delta, cap=4)
    after_first = torch.rand(1)
    torch.manual_seed(7)
    second = decompose(delta, cap=4)
    assert torch.equal(first.u, second.u) and torch.equal(first.vh, second.vh)
    assert torch.equal(first.s, second.s)
    assert float(after_first) == float(torch.rand(1))  # the call drew nothing from it


def test_the_oversample_is_what_switches_to_the_exact_path(monkeypatch: pytest.MonkeyPatch) -> None:
    delta = with_spectrum([3.0, 2.0, 1.0], out=40, inn=30)
    assert OVERSAMPLE == 10
    assert not decompose(delta, cap=4).exact  # 4 + 10 < 30
    assert decompose(delta, cap=20).exact  # 20 + 10 >= 30
    monkeypatch.setattr(factors_module, "OVERSAMPLE", 40)
    assert decompose(delta, cap=4).exact


def test_a_fixed_rank_is_the_cap_and_looks_at_no_value() -> None:
    delta = with_spectrum([3.0, 2.0, 1.0], out=40, inn=30)
    assert pick_rank(fixed(6), decompose(delta, cap=6), 6) == 6
    assert pick_rank(fixed(6), decompose(delta * 0.0, cap=6), 6) == 6


def test_sv_ratio_keeps_the_values_above_the_first_over_the_ratio() -> None:
    delta = with_spectrum([10.0, 5.0, 2.0, 1.0, 0.5], out=40, inn=30)
    found = decompose(delta, cap=5)
    assert pick_rank(rule(RankMethod.SV_RATIO, 4.0, 5), found, 5) == 2  # above 10 / 4: 10 and 5
    assert pick_rank(rule(RankMethod.SV_RATIO, 1.5, 5), found, 5) == 1  # above 10 / 1.5: only 10
    assert pick_rank(rule(RankMethod.SV_RATIO, 6.0, 5), found, 5) == 3  # above 10 / 6: 10, 5, 2
    assert pick_rank(rule(RankMethod.SV_RATIO, 100.0, 5), found, 5) == 5  # all, up to the cap


def test_sv_fro_is_measured_against_the_exact_total_not_the_truncated_spectrum() -> None:
    # One value of 10 and 59 of 1: the 14 values the randomized path keeps (cap 4 plus the
    # oversample) hold 113 of the true total of 159.
    delta = with_spectrum([10.0] + [1.0] * 59, out=96, inn=80)
    found = decompose(delta, cap=4)
    assert not found.exact
    assert found.total == pytest.approx(159.0, rel=1e-4)
    # 90% of the norm is 81% of 159 = 128.8: the top values never reach it, so the cap is taken.
    # Against the truncated spectrum (113 in all) it would be 91.5, reached by the first value.
    assert pick_rank(rule(RankMethod.SV_FRO, 0.9, 4), found, 4) == 4
    assert pick_rank(rule(RankMethod.SV_FRO, 0.7, 4), found, 4) == 1  # 49% of 159 = 77.9 < 100
    assert found.kept(1) / found.total == pytest.approx(100.0 / 159.0, rel=1e-4)


def test_sv_fro_on_an_exact_spectrum_matches_the_rule_of_the_rank_rules() -> None:
    delta = with_spectrum([10.0, 5.0, 2.0, 1.0], out=8, inn=6)
    found = decompose(delta, cap=4)
    assert found.exact
    # squares 100, 25, 4, 1 of 130: 96.2% is reached with the first two, 99.2% with three
    assert pick_rank(rule(RankMethod.SV_FRO, 0.95, 4), found, 4) == 2
    assert pick_rank(rule(RankMethod.SV_FRO, 0.99, 4), found, 4) == 3


def test_a_dynamic_rule_gives_rank_one_to_an_update_with_no_energy() -> None:
    delta = with_spectrum([1e-8], out=40, inn=30)
    assert pick_rank(RankRule(RankMethod.SV_RATIO, 2.0, 5), decompose(delta, cap=5), 5) == 1


def test_kept_energy_never_goes_above_the_total() -> None:
    delta = with_spectrum([3.0, 2.0, 1.0], out=8, inn=6)
    found = decompose(delta, cap=3)
    assert found.kept(3) <= found.total * (1 + 1e-9)
