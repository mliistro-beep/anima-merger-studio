"""The numbers of a LoRA extraction: the tuned model back, the truncated SVD, a known LoRA."""

from pathlib import Path

import pytest
import torch

from anima_merger.core.lora_rank_rules import RankMethod
from tests.unit.bake_helpers import bake, entry, make_checkpoint
from tests.unit.bake_helpers import make_lora as make_bake_lora
from tests.unit.conversion_helpers import reference_tensors
from tests.unit.lora_extract_helpers import (
    WIDE_DIMS,
    extract,
    fixed,
    full_rank,
    low_rank,
    max_error,
    module_keys,
    pair,
    rule,
    shape_of,
    truncated,
)
from tests.unit.lora_merge_helpers import dense_updates, module_ranks


def differences(base: Path, tuned: Path) -> dict[str, torch.Tensor]:
    """module path -> float64 B - A, for the attention and MLP modules."""
    a, b = reference_tensors(base), reference_tensors(tuned)
    return {
        key.removesuffix(".weight"): b[f"net.{key}"].double() - a[f"net.{key}"].double()
        for key in module_keys()
    }


def test_extracting_at_full_rank_and_baking_it_into_the_base_gives_back_the_tuned_model(
    tmp_path: Path,
) -> None:
    base, tuned = pair(tmp_path)
    result, out = extract(tmp_path, base, tuned, fixed(4096), name="lora.safetensors")
    assert result.summary.energy_share == pytest.approx(1.0, abs=1e-6)
    baked, path = bake(tmp_path, base, [entry(base, out)], name="baked.safetensors")
    got, want = reference_tensors(path), reference_tensors(tuned)
    assert set(got) == set(want)
    for key in got:
        if key.removeprefix("net.") in set(module_keys()):
            assert max_error(got[key].double(), want[key].double()) < 1e-5, key
        else:
            assert torch.equal(got[key], want[key]), key


def test_a_rank_r_extraction_is_the_truncated_svd_of_each_difference(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    result, out = extract(tmp_path, base, tuned, fixed(3))
    wanted = differences(base, tuned)
    got = dense_updates(out, 28)
    shares = {item.module: item.energy_share for item in result.modules}
    assert set(got) == set(wanted) and len(got) == 280
    for module, update in wanted.items():
        assert max_error(got[module], truncated(update, 3)) < 1e-4, module
        s = torch.linalg.svdvals(update)
        expected = float((s[:3] ** 2).sum() / (s**2).sum())
        assert shares[module] == pytest.approx(expected, abs=1e-5), module
    total = sum(float((u**2).sum()) for u in wanted.values())
    kept = sum(float((truncated(u, 3) ** 2).sum()) for u in wanted.values())
    assert result.summary.energy_share == pytest.approx(kept / total, abs=1e-5)


def test_the_randomized_path_gives_the_exact_truncated_svd_of_a_low_rank_difference(
    tmp_path: Path,
) -> None:
    def delta(key: str, shape: tuple[int, ...], index: int) -> torch.Tensor:
        return low_rank(shape, 4, seed=index)

    base, tuned = pair(tmp_path, dims=WIDE_DIMS, delta=delta)
    result, out = extract(tmp_path, base, tuned, fixed(4))
    wanted = differences(base, tuned)
    got = dense_updates(out, 28)
    big = [
        m for m in wanted if min(wanted[m].shape) > 4 + 10
    ]  # the sketch is smaller than the matrix
    assert len(big) > 200
    for module in big:
        assert max_error(got[module], wanted[module]) < 1e-4, module
    shares = {item.module: item.energy_share for item in result.modules}
    assert all(shares[m] == pytest.approx(1.0, abs=1e-5) for m in big)


def test_the_randomized_path_loses_almost_nothing_against_the_best_rank_r_matrix(
    tmp_path: Path,
) -> None:
    def delta(key: str, shape: tuple[int, ...], index: int) -> torch.Tensor:
        # a rank-3 difference plus noise: the fourth direction is one of many alike
        return low_rank(shape, 3, seed=index) + full_rank(shape, seed=500 + index, scale=0.002)

    base, tuned = pair(tmp_path, dims=WIDE_DIMS, delta=delta)
    result, out = extract(tmp_path, base, tuned, fixed(4))
    wanted = differences(base, tuned)
    got = dense_updates(out, 28)
    shares = {item.module: item.energy_share for item in result.modules}
    big = [m for m in wanted if min(wanted[m].shape) > 4 + 10]
    for module in big:
        best = float(((wanted[module] - truncated(wanted[module], 4)) ** 2).sum())
        error = float(((wanted[module] - got[module]) ** 2).sum())
        total = float((wanted[module] ** 2).sum())
        assert error <= best * 1.05 + 1e-9 * total, module  # within 5% of the optimal error
        s = torch.linalg.svdvals(wanted[module])
        assert shares[module] == pytest.approx(float((s[:4] ** 2).sum() / (s**2).sum()), abs=2e-3)
        assert shares[module] == pytest.approx(1.0 - error / total, abs=1e-4)  # true to the file


def test_a_lora_baked_into_the_base_is_found_again(tmp_path: Path) -> None:
    base = make_checkpoint(tmp_path, "base.safetensors")
    lora = make_bake_lora(tmp_path, "known.safetensors", rank=2, alpha=1.0, seed=9)
    _, tuned = bake(tmp_path, base, [entry(base, lora)], name="tuned.safetensors")
    for rank in (2, 5):
        _, out = extract(tmp_path, base, tuned, fixed(rank), name=f"found{rank}.safetensors")
        want, got = dense_updates(lora, 28), dense_updates(out, 28)
        assert set(got) == set(want)
        for module, update in want.items():
            assert max_error(got[module], update) < 1e-3, (rank, module)


def test_two_runs_give_the_same_bytes_on_both_paths(tmp_path: Path) -> None:
    for dims, name in ((None, "tiny"), (WIDE_DIMS, "wide")):
        folder = tmp_path / name
        folder.mkdir()
        base, tuned = pair(folder) if dims is None else pair(folder, dims=dims)
        _, first = extract(folder, base, tuned, fixed(4), name="one.safetensors")
        _, second = extract(folder, base, tuned, fixed(4), name="two.safetensors")
        assert first.read_bytes() == second.read_bytes()


def test_the_ranks_are_capped_by_the_size_of_each_module(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    result, out = extract(tmp_path, base, tuned, rule(RankMethod.SV_RATIO, 1e9, 4096))
    ranks = module_ranks(out, 28)
    assert {ranks[m.module] for m in result.modules} == {8, 5}  # 8 x 8 and 8 x 5 at most
    assert ranks["blocks.0.cross_attn.k_proj"] == 5
    assert ranks["blocks.0.self_attn.q_proj"] == 8


def test_the_energy_of_a_dynamic_rule_is_measured_against_the_exact_total(tmp_path: Path) -> None:
    def delta(key: str, shape: tuple[int, ...], index: int) -> torch.Tensor:
        return full_rank(shape, seed=index, scale=0.05)

    base, tuned = pair(tmp_path, dims=WIDE_DIMS, delta=delta)
    result, _ = extract(tmp_path, base, tuned, rule(RankMethod.SV_FRO, 0.5, 4))
    wanted = differences(base, tuned)
    for item in result.modules:
        s = torch.linalg.svdvals(wanted[item.module])
        total = float((s**2).sum())
        # the rule keeps the fewest values reaching 25% of the energy, never more than 4
        reach = int(torch.searchsorted((s**2).cumsum(0) / total, torch.tensor(0.25)).item()) + 1
        assert item.rank == min(reach, 4, min(wanted[item.module].shape)), item.module


def test_shapes_used_by_the_helpers_match_the_checkpoint(tmp_path: Path) -> None:
    base, _ = pair(tmp_path)
    assert shape_of(base, "blocks.0.cross_attn.k_proj.weight") == (8, 5)
