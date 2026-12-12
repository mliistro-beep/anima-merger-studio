"""Review fixes of the LoRA extraction: fixed-rank speed, overflow, same file, SVD settings,
two-pass check, empty plans, mixed types and the words of the warning."""

import os
from pathlib import Path
from typing import Any

import pytest
import torch

from anima_merger.core import lora_extract as extract_module
from anima_merger.core import lora_extract_factors as factors_module
from anima_merger.core import lora_extract_plan as plan_module
from anima_merger.core import lora_extract_tensors as tensors_module
from anima_merger.core.lora_extract import check_lora_extract
from anima_merger.core.lora_extract_errors import LoraExtractError, NothingToExtract
from anima_merger.core.lora_extract_factors import decompose, make_factors
from anima_merger.core.lora_extract_plan import build_extract_plan, prepare_extract
from anima_merger.core.lora_extract_result import extracted_modules
from anima_merger.core.lora_rank_rules import RankMethod
from anima_merger.core.precision import Precision
from anima_merger.core.safety_types import Code, SafetyCheckFailed
from tests.unit.conversion_helpers import names_in_dir
from tests.unit.lora_extract_helpers import (
    WIDE_DIMS,
    error_of,
    extract,
    fixed,
    full_rank,
    pair,
    request_for,
    retype_copy,
    rule,
)


class Spy:
    """Counts the calls of a function it wraps."""

    def __init__(self, function: Any) -> None:
        self.function = function
        self.calls = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self.function(*args, **kwargs)


# A: fixed rank decomposes once ------------------------------------------------------------


def test_a_fixed_rank_decomposes_each_module_once_and_a_dynamic_rule_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def delta(key: str, shape: tuple[int, ...], index: int) -> torch.Tensor | None:
        return None if index % 4 == 0 else full_rank(shape, seed=index)

    base, tuned = pair(tmp_path, delta=delta)
    spy = Spy(tensors_module.decompose)  # type: ignore[attr-defined]
    monkeypatch.setattr(tensors_module, "decompose", spy)
    result, _ = extract(tmp_path, base, tuned, fixed(3))
    assert result.summary.identical == 70 and spy.calls == 210
    spy.calls = 0
    extract(tmp_path, base, tuned, rule(RankMethod.SV_FRO, 0.9, 8), name="dyn.safetensors")
    assert spy.calls == 2 * 210


def test_a_fixed_rank_recipe_has_no_energy_but_the_result_has_it(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    result, out = extract(tmp_path, base, tuned, fixed(1))
    assert result.recipe.energy_kept is None
    assert result.summary.energy_share is not None and 0.0 < result.summary.energy_share < 0.9
    assert all(m.energy_share is not None for m in result.modules)
    assert len(result.summary.weakest) == 5 and result.summary.low
    assert any("less than 90%" in text for text in result.warnings)
    assert Code.EXTRACT_ENERGY_LOST in {finding.code for finding in result.findings}
    dynamic, _ = extract(
        tmp_path, base, tuned, rule(RankMethod.SV_FRO, 0.5, 8), name="d.safetensors"
    )
    assert dynamic.recipe.energy_kept is not None
    assert out.exists()


def test_a_fixed_rank_check_with_a_scan_is_exact_in_size_and_has_no_energy(
    tmp_path: Path,
) -> None:
    def delta(key: str, shape: tuple[int, ...], index: int) -> torch.Tensor | None:
        return None if index % 5 == 0 else full_rank(shape, seed=index)

    base, tuned = pair(tmp_path, delta=delta)
    scanned = check_lora_extract(request_for(base, tuned, fixed(4)), scan=True)
    _, out = extract(tmp_path, base, tuned, fixed(4))
    assert scanned.summary.identical == 56 and scanned.summary.energy_share is None
    assert scanned.estimated_bytes == out.stat().st_size


# S1: overflow of the sketch ---------------------------------------------------------------


def test_a_difference_of_3e37_is_decomposed_without_overflow() -> None:
    generator = torch.Generator().manual_seed(4)
    delta = 3e37 * torch.rand(200, 300, generator=generator).sub(0.5)
    outcome = error_of(lambda: decompose(delta, cap=4))
    assert outcome is None, repr(outcome)
    found = decompose(delta, cap=4)
    assert not found.exact
    assert bool(torch.isfinite(found.s).all()), "the singular values overflowed"
    exact = torch.linalg.svdvals(delta.double())
    assert torch.allclose(found.s[:4], exact[:4], rtol=0.1)
    down, up = make_factors(found, 4)
    assert bool(torch.isfinite(down).all() and torch.isfinite(up).all())


# P1: the same file twice is an error -------------------------------------------------------


def test_the_same_file_twice_stops_the_extraction_before_any_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, _ = pair(tmp_path)
    link = tmp_path / "link.safetensors"
    os.symlink(base, link)
    hashing, measuring = (
        Spy(extract_module.hash_files),  # type: ignore[attr-defined]
        Spy(extract_module.measure_modules),  # type: ignore[attr-defined]
    )
    monkeypatch.setattr(extract_module, "hash_files", hashing)
    monkeypatch.setattr(extract_module, "measure_modules", measuring)
    before = set(names_in_dir(tmp_path))
    for second in (base, link):
        error = error_of(lambda s=second: extract(tmp_path, base, s))  # type: ignore[misc]
        assert isinstance(error, SafetyCheckFailed), repr(error)
        assert "two different files" in str(error) and "base model" in str(error)
    assert hashing.calls == measuring.calls == 0 and set(names_in_dir(tmp_path)) == before


def test_a_check_of_the_same_file_twice_has_an_error_and_does_not_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, _ = pair(tmp_path)
    measuring = Spy(extract_module.measure_modules)  # type: ignore[attr-defined]
    monkeypatch.setattr(extract_module, "measure_modules", measuring)
    for scan in (False, True):
        check = check_lora_extract(request_for(base, base), scan=scan)
        assert [f.code.value for f in check.report.errors] == ["extract_same_file"]
        assert not check.scanned
    assert measuring.calls == 0


# P2 and P3: the SVD settings --------------------------------------------------------------


def test_the_power_iterations_default_is_4_and_the_recipe_records_the_settings(
    tmp_path: Path,
) -> None:
    assert factors_module.POWER_ITERATIONS == 4
    base, tuned = pair(tmp_path)
    result, _ = extract(tmp_path, base, tuned, fixed(4))
    svd = getattr(result.recipe, "svd", None)
    assert svd is not None
    assert (svd.method, svd.oversample, svd.power_iterations, svd.seed) == (
        "exact",
        factors_module.OVERSAMPLE,
        factors_module.POWER_ITERATIONS,
        factors_module.SEED,
    )


@pytest.mark.parametrize(("rank", "method"), [(4, "randomized"), (50, "mixed"), (60, "exact")])
def test_the_recipe_says_which_svd_method_the_modules_used(
    tmp_path: Path, rank: int, method: str
) -> None:
    base, tuned = pair(tmp_path, dims=WIDE_DIMS, delta=lambda k, s, i: full_rank(s, seed=i))
    check = check_lora_extract(request_for(base, tuned, fixed(rank)))
    svd = getattr(check.recipe, "svd", None)
    assert svd is not None and svd.method == method


# P4: energies without a float64 copy -----------------------------------------------------


def test_the_energy_of_a_matrix_is_a_float64_norm_not_a_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = Spy(torch.linalg.vector_norm)
    monkeypatch.setattr(torch.linalg, "vector_norm", spy)
    generator = torch.Generator().manual_seed(1)
    found = decompose(torch.randn(100, 80, generator=generator), cap=4)
    assert spy.calls >= 1, "the energy was not taken with vector_norm"
    assert found.total > 0.0


# P5: a drift between the two passes ------------------------------------------------------


def test_a_dynamic_second_pass_that_drifts_from_the_first_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, tuned = pair(tmp_path)
    real = tensors_module.decompose  # type: ignore[attr-defined]
    state = {"calls": 0}

    def drifting(delta: torch.Tensor, cap: int) -> Any:
        state["calls"] += 1
        found = real(delta, cap)
        if state["calls"] > 280:  # the write pass
            return type(found)(found.u, found.s * 1.01, found.vh, found.total, found.exact, cap)
        return found

    monkeypatch.setattr(tensors_module, "decompose", drifting)
    before = set(names_in_dir(tmp_path))
    error = error_of(lambda: extract(tmp_path, base, tuned, rule(RankMethod.SV_FRO, 0.9, 8)))
    assert isinstance(error, LoraExtractError), repr(error)
    assert "changed between the two passes" in str(error)
    assert set(names_in_dir(tmp_path)) == before


# P6: empty plans and mixed types ---------------------------------------------------------


def test_a_plan_with_no_module_is_a_typed_error_with_advice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, tuned = pair(tmp_path)
    monkeypatch.setattr(plan_module, "group_of", lambda target: None)
    request = request_for(base, tuned)
    error = error_of(lambda: build_extract_plan(request, prepare_extract(request)))
    assert isinstance(error, NothingToExtract), repr(error)
    assert "no module" in str(error) and "Choose" in str(error)


def test_mixed_bf16_and_fp16_weights_are_written_in_fp32_with_the_warning(tmp_path: Path) -> None:
    from tests.unit.lora_extract_helpers import module_keys

    base, tuned = pair(tmp_path)
    changes = {k: "F16" if i % 2 else "BF16" for i, k in enumerate(module_keys())}
    both = retype_copy(tuned, tmp_path / "both.safetensors", changes)
    request = request_for(base, both, fixed(2))
    plan = build_extract_plan(request, prepare_extract(request))
    assert plan.stored_types == ("BF16", "F16")
    assert plan.precision is Precision.FP32
    result, _ = extract(tmp_path, base, both, fixed(2))
    assert Code.EXTRACT_MIXED_TYPES in {f.code for f in check_lora_extract(request).report.warnings}
    assert any("widest" in text and "fp32" in text for text in result.warnings)


def test_a_single_stored_type_is_kept_and_an_unsupported_one_alone_needs_a_precision(
    tmp_path: Path,
) -> None:
    from tests.unit.bake_helpers import retyped
    from tests.unit.lora_extract_helpers import module_keys

    base, tuned = pair(tmp_path)
    all_16 = retype_copy(tuned, tmp_path / "all16.safetensors", dict.fromkeys(module_keys(), "F16"))
    request = request_for(base, all_16)
    plan = build_extract_plan(request, prepare_extract(request))
    assert plan.precision is Precision.FP16 and plan.stored_types == ("F16",)
    keys = {f"net.{k}": "F64" for k in module_keys()}
    wide = retyped(tuned, tmp_path / "f64.safetensors", keys)
    request = request_for(base, wide)
    error = error_of(lambda: build_extract_plan(request, prepare_extract(request)))
    assert error is not None and "fp32, bf16 or fp16" in str(error), repr(error)


# P7: no silent group ---------------------------------------------------------------------


def test_a_module_outside_every_group_is_an_error_not_attention(tmp_path: Path) -> None:
    from dataclasses import replace

    base, tuned = pair(tmp_path)
    request = request_for(base, tuned)
    plan = build_extract_plan(request, prepare_extract(request))
    final = plan.prepared.base.model.profile.lora_targets["final_layer.linear"]
    odd = replace(plan, modules=(replace(plan.modules[0], target=final),))
    error = error_of(lambda: extracted_modules(odd, None))
    assert isinstance(error, ValueError), repr(error)


# P9: the words of the warning ------------------------------------------------------------


def test_the_energy_warning_says_a_flat_spectrum_can_cost_a_little(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    result, _ = extract(tmp_path, base, tuned, fixed(1))
    (text,) = [w for w in result.warnings if "less than 90%" in w]
    assert "flat spectrum" in text and "randomized" in text


def test_a_difference_with_a_non_finite_value_is_a_typed_error() -> None:
    delta = torch.ones(20, 30)
    delta[3, 4] = float("inf")
    error = error_of(lambda: decompose(delta, cap=4))
    assert error is not None and type(error).__name__ == "InvalidDeltaValue", repr(error)


def test_the_same_file_test_falls_back_to_the_paths_when_a_file_cannot_be_read() -> None:
    from anima_merger.core.lora_extract_check import _same_file_findings

    assert _same_file_findings([Path("nowhere/a.safetensors"), Path("nowhere/b.safetensors")]) == ()
    assert len(_same_file_findings([Path("nowhere/a.safetensors")] * 2)) == 1
