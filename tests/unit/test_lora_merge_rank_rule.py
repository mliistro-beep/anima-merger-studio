"""The svd mode of the LoRA merge with a rank rule: request, factors, plan, run, recipe."""

import json
from pathlib import Path

import pytest
import torch

from anima_merger.core.io import read_header
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_merge import check_lora_merge
from anima_merger.core.lora_merge_errors import InvalidLoraMergeRequest
from anima_merger.core.lora_merge_factors import Part, ruled_energy
from anima_merger.core.lora_merge_request import LoraMergeRequest, MergeMode
from anima_merger.core.lora_rank_rules import RankMethod, RankRule, choose_rank
from anima_merger.core.recipe import RECIPE_KEY
from tests.unit.conversion_helpers import names_in_dir
from tests.unit.lora_merge_helpers import (
    dense_updates,
    entry,
    expected_sum,
    make_lora,
    merge,
    module_ranks,
    request_for,
)

FRO = RankRule(RankMethod.SV_FRO, 0.8, 8)


def two_loras(folder: Path) -> tuple[Path, Path]:
    return (
        make_lora(folder, "a.safetensors", rank=4),
        make_lora(folder, "b.safetensors", rank=4, seed=2),
    )


def expected_ranks(paths: list[Path], rule: RankRule) -> dict[str, int]:
    """module path -> the rank the rule gives on the true singular values of the dense sum."""
    sums = expected_sum([(path, 1.0) for path in paths])
    return {
        name: choose_rank(rule, torch.linalg.svdvals(update).tolist(), min(8, *update.shape))
        for name, update in sums.items()
    }


# request ------------------------------------------------------------------------------------


def test_the_svd_mode_takes_a_rule_instead_of_a_rank(tmp_path: Path) -> None:
    one = entry(make_lora(tmp_path))
    request = LoraMergeRequest((one,), mode=MergeMode.SVD, rank_rule=FRO)
    assert request.rank is None and request.rank_rule == FRO
    assert request.rule == FRO


def test_a_fixed_rank_gives_a_fixed_rule(tmp_path: Path) -> None:
    one = entry(make_lora(tmp_path))
    request = LoraMergeRequest((one,), mode=MergeMode.SVD, rank=6)
    assert request.rule == RankRule(RankMethod.FIXED, None, 6)


def test_a_fixed_rule_is_the_same_as_the_rank(tmp_path: Path) -> None:
    one = entry(make_lora(tmp_path))
    fixed = RankRule(RankMethod.FIXED, None, 6)
    request = LoraMergeRequest((one,), mode=MergeMode.SVD, rank_rule=fixed)
    assert request.rank == 6 and request.rank_rule is None and request.rule == fixed


def test_concat_has_no_rule(tmp_path: Path) -> None:
    one = entry(make_lora(tmp_path))
    assert LoraMergeRequest((one,)).rule is None
    with pytest.raises(InvalidLoraMergeRequest, match="only applies to the svd mode"):
        LoraMergeRequest((one,), rank_rule=FRO)


def test_a_rank_and_a_rule_together_are_refused(tmp_path: Path) -> None:
    one = entry(make_lora(tmp_path))
    with pytest.raises(InvalidLoraMergeRequest, match="not both"):
        LoraMergeRequest((one,), mode=MergeMode.SVD, rank=4, rank_rule=FRO)


def test_the_svd_mode_needs_a_rank_or_a_rule(tmp_path: Path) -> None:
    one = entry(make_lora(tmp_path))
    with pytest.raises(InvalidLoraMergeRequest, match="rank or a rank rule"):
        LoraMergeRequest((one,), mode=MergeMode.SVD)


def test_a_rule_must_be_a_rank_rule(tmp_path: Path) -> None:
    one = entry(make_lora(tmp_path))
    with pytest.raises(InvalidLoraMergeRequest, match="RankRule"):
        LoraMergeRequest((one,), mode=MergeMode.SVD, rank_rule="sv_fro")  # type: ignore[arg-type]


# factors ------------------------------------------------------------------------------------

OUT, IN = 12, 9


def part(rank: int, factor: float, seed: int) -> Part:
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(rank, IN, generator=generator),
        torch.randn(OUT, rank, generator=generator),
        factor,
    )


def dense(parts: list[Part]) -> torch.Tensor:
    return sum((f * (u.double() @ d.double()) for d, u, f in parts), torch.zeros(OUT, IN).double())


@pytest.mark.parametrize("param", [0.5, 0.9, 0.99])
def test_the_ruled_energy_chooses_on_the_true_singular_values(param: float) -> None:
    parts = [part(4, 1.0, 1), part(3, -0.5, 2)]
    rule = RankRule(RankMethod.SV_FRO, param, 20)
    values = torch.linalg.svdvals(dense(parts))
    want = choose_rank(rule, values.tolist(), 7)
    got = ruled_energy(parts, rule, 7)
    squares = values.square()
    assert got.rank == want
    assert got.kept == pytest.approx(float(squares[:want].sum()), rel=1e-5)
    assert got.total == pytest.approx(float(squares.sum()), rel=1e-5)
    assert got.reference > 0


# run ----------------------------------------------------------------------------------------


def test_the_ranks_of_the_output_are_the_ranks_the_rule_gives(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    result, out = merge(
        tmp_path, [entry(a), entry(b)], mode="svd", rank_rule=FRO, metadata="minimal"
    )
    want = expected_ranks([a, b], FRO)
    assert module_ranks(out, 28) == want
    assert len(set(want.values())) > 1  # the rule really gave different ranks
    assert result.energy is not None
    assert {item.module: item.rank for item in result.energy.modules} == want
    assert (result.stats.min_rank, result.stats.max_rank) == (
        min(want.values()),
        max(want.values()),
    )


def test_the_output_is_the_truncated_sum_at_each_ranks(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    _, out = merge(tmp_path, [entry(a), entry(b)], mode="svd", rank_rule=FRO)
    sums = expected_sum([(a, 1.0), (b, 1.0)])
    got = dense_updates(out, 28)
    for name, update in sums.items():
        u, s, vh = torch.linalg.svd(update)
        rank = module_ranks(out, 28)[name]
        best = (u[:, :rank] * s[:rank]) @ vh[:rank]
        assert float((got[name] - best).abs().max()) <= 1e-4 * float(update.abs().max())


def test_the_energy_matches_what_the_rank_discards(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    result, _ = merge(tmp_path, [entry(a), entry(b)], mode="svd", rank_rule=FRO)
    assert result.energy is not None
    sums = expected_sum([(a, 1.0), (b, 1.0)])
    for item in result.energy.modules:
        squares = torch.linalg.svdvals(sums[item.module]).square()
        assert item.share == pytest.approx(
            float(squares[: item.rank].sum() / squares.sum()), rel=1e-4
        )


def test_the_file_and_its_header_hold_the_chosen_sizes_and_no_uniform_dim(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    request = request_for([entry(a), entry(b)], mode="svd", rank_rule=FRO, metadata="first")
    _, out = merge(tmp_path, [entry(a), entry(b)], mode="svd", rank_rule=FRO, metadata="first")
    header = read_header(out)
    assert "ss_network_dim" not in header.metadata
    assert check_lora_merge(request).stats.max_rank == 8  # without a scan: the most it can be


def test_a_uniform_result_gets_the_dim(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    rule = RankRule(RankMethod.SV_CUMULATIVE, 1.0, 3)  # every module needs more than 3
    _, out = merge(tmp_path, [entry(a), entry(b)], mode="svd", rank_rule=rule, metadata="minimal")
    assert set(module_ranks(out, 28).values()) == {3}
    assert read_header(out).metadata["ss_network_dim"] == "3"


def test_the_recipe_records_the_rule(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    result, out = merge(tmp_path, [entry(a), entry(b)], mode="svd", rank_rule=FRO)
    data = json.loads(read_header(out).metadata[RECIPE_KEY])
    assert data["rank"] == 8 and data["rank_method"] == "sv_fro" and data["rank_param"] == 0.8
    assert data["operation"] == "lora_merge" and data["mode"] == "svd"
    assert result.recipe.rank_method == "sv_fro" and result.recipe.energy_kept is not None


def test_a_fixed_rank_recipe_has_no_rule_fields(tmp_path: Path) -> None:
    a, _ = two_loras(tmp_path)
    _, out = merge(tmp_path, [entry(a)], mode="svd", rank=2)
    data = json.loads(read_header(out).metadata[RECIPE_KEY])
    assert "rank_method" not in data and "rank_param" not in data


def test_the_warning_names_the_rule(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    rule = RankRule(RankMethod.SV_FRO, 0.3, 8)
    result, _ = merge(tmp_path, [entry(a), entry(b)], mode="svd", rank_rule=rule)
    text = " ".join(result.warnings)
    assert "sv_fro 0.3, at most 8 per module" in text


def test_the_estimate_with_a_scan_is_the_size_of_the_file(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    request = request_for([entry(a), entry(b)], mode="svd", rank_rule=FRO)
    check = check_lora_merge(request, scan=True)
    assert check.energy is not None and check.energy.modules
    _, out = merge(tmp_path, [entry(a), entry(b)], mode="svd", rank_rule=FRO)
    assert 0 <= check.estimated_bytes - read_header(out).file_size <= 16
    assert (check.stats.min_rank, check.stats.max_rank) == tuple(
        f(module_ranks(out, 28).values()) for f in (min, max)
    )


def test_a_check_without_a_scan_has_no_energy_and_makes_no_file(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    before = set(names_in_dir(tmp_path))
    check = check_lora_merge(request_for([entry(a), entry(b)], mode="svd", rank_rule=FRO))
    assert check.energy is None and set(names_in_dir(tmp_path)) == before


def test_the_scan_can_be_cancelled_and_reports_progress(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    request = request_for([entry(a), entry(b)], mode="svd", rank_rule=FRO)
    seen: list[tuple[int, int]] = []
    check_lora_merge(request, scan=True, progress=lambda d, t: seen.append((d, t)))
    assert seen[-1][0] == seen[-1][1] and [d for d, _ in seen] == sorted(d for d, _ in seen)
    with pytest.raises(Cancelled):
        check_lora_merge(request, scan=True, cancel=lambda: True)


def test_a_scan_of_a_concat_merge_reads_nothing(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    check = check_lora_merge(request_for([entry(a), entry(b)]), scan=True)
    assert check.energy is None


def test_the_file_has_exactly_the_ranks_chosen_in_the_first_pass(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    request = request_for([entry(a), entry(b)], mode="svd", rank_rule=FRO)
    scanned = check_lora_merge(request, scan=True)
    _, out = merge(tmp_path, [entry(a), entry(b)], mode="svd", rank_rule=FRO)
    assert {r.module: r.rank for r in scanned.ranks} == module_ranks(out, 28)
    assert module_ranks(out, 28) == expected_ranks([a, b], FRO)


def test_progress_ends_at_the_total_with_a_rule(tmp_path: Path) -> None:
    a, b = two_loras(tmp_path)
    calls: list[tuple[int, int]] = []
    merge(
        tmp_path,
        [entry(a), entry(b)],
        mode="svd",
        rank_rule=FRO,
        progress=lambda d, t: calls.append((d, t)),
    )
    assert calls[-1][0] == calls[-1][1] and len({t for _, t in calls}) == 1
    assert [d for d, _ in calls] == sorted(d for d, _ in calls)
