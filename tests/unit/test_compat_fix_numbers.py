"""The numbers of the conflict fix on whole files, against dense float64 computations."""

from pathlib import Path

import pytest
import torch

from anima_merger.core.safety_types import Code
from tests.unit.compat_fix_helpers import (
    changed_suffix,
    codes,
    dense,
    first_blocks,
    inner,
    projected,
    run_fix,
    tensors_of,
    two_loras,
    unchanged_suffix,
)
from tests.unit.compat_helpers import factors_lora, pattern_fn, random_fn
from tests.unit.epochs_helpers import scaled

SMALL = first_blocks(4)
TOLERANCE = 1e-5
SIDES = ["output", "input"]


def relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).abs().max()) / max(float(want.abs().max()), 1e-12)


def files(tmp_path: Path, **options: object) -> tuple[Path, Path]:
    return two_loras(tmp_path, only=SMALL, alpha=1.5, **options)  # type: ignore[arg-type]


@pytest.mark.parametrize("side", SIDES)
def test_amount_0_writes_exactly_the_tensors_of_the_fixed_lora(tmp_path: Path, side: str) -> None:
    ref, fix = files(tmp_path)
    result, out = run_fix(tmp_path, ref, fix, amount=0.0, side=side)
    want, got = tensors_of(fix), tensors_of(out)
    assert set(got) == set(want)
    assert all(got[k].dtype == want[k].dtype and torch.equal(got[k], want[k]) for k in want)
    assert not result.report.changed
    assert result.report.counts.corrected == 0
    assert result.report.total.remaining == 1.0
    assert result.report.total.before == result.report.total.after
    assert Code.FIX_NOTHING_CHANGED in codes(result.report)


@pytest.mark.parametrize("side", SIDES)
def test_amount_1_leaves_no_inner_product_and_changes_only_the_matrices_of_the_side(
    tmp_path: Path, side: str
) -> None:
    ref, fix = files(tmp_path)
    result, out = run_fix(tmp_path, ref, fix, side=side)
    want, got = tensors_of(fix), tensors_of(out)
    assert set(got) == set(want)
    assert {k: v.shape for k, v in got.items()} == {k: v.shape for k, v in want.items()}
    changed = {k for k in want if not torch.equal(got[k], want[k])}
    assert changed and all(k.endswith(changed_suffix(side)) for k in changed)
    for key in want:
        if key.endswith((unchanged_suffix(side), ".alpha")):
            assert torch.equal(got[key], want[key]), key
    fixed, reference, before = dense(out), dense(ref), dense(fix)
    assert set(fixed) == set(reference)
    for module, update in fixed.items():
        scale = float(update.norm() * reference[module].norm())
        assert abs(inner(update, reference[module])) <= 1e-6 * scale, module
        assert float(update.norm()) < float(before[module].norm())
    assert result.report.total.after.cosine == pytest.approx(0.0, abs=1e-6)
    assert result.report.total.before.cosine is not None
    assert abs(result.report.total.before.cosine) > 0.01
    assert result.report.counts.corrected == len(want) // 3


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("amount", [0.33, 0.75, 1.0])
@pytest.mark.parametrize("directions", [1, 3, 8, "all"])
def test_the_fixed_update_is_the_dense_projection_for_any_amount_and_directions(
    tmp_path: Path, amount: float, directions: int | str, side: str
) -> None:
    ref, fix = two_loras(tmp_path, random_fn(1, rank=3), random_fn(2, rank=4), only=SMALL)
    _, out = run_fix(tmp_path, ref, fix, amount=amount, directions=directions, side=side)
    reference, before, got = dense(ref), dense(fix), dense(out)
    count = None if directions == "all" else int(directions)
    for module, update in before.items():
        want = projected(update, reference[module], amount, count, side)
        assert relative(got[module], want) <= TOLERANCE, module


@pytest.mark.parametrize("side", SIDES)
def test_fixing_twice_gives_what_fixing_once_gives(tmp_path: Path, side: str) -> None:
    ref, fix = files(tmp_path)
    _, once = run_fix(tmp_path, ref, fix, name="once.safetensors", side=side)
    _, twice = run_fix(tmp_path, ref, once, name="twice.safetensors", side=side)
    first, second, start = dense(once), dense(twice), dense(fix)
    assert any(relative(first[m], start[m]) > 1e-2 for m in first)  # the first fix did change it
    assert all(relative(second[m], first[m]) <= TOLERANCE for m in first)


@pytest.mark.parametrize("side", SIDES)
def test_a_reference_orthogonal_to_the_fixed_lora_changes_nothing(
    tmp_path: Path, side: str
) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", pattern_fn([0], [0]), only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", pattern_fn([1], [1]), only=SMALL)
    result, out = run_fix(tmp_path, ref, fix, side=side)
    want, got = dense(fix), dense(out)
    assert all(relative(got[m], want[m]) <= 1e-9 for m in want)
    assert result.report.total.remaining == pytest.approx(1.0, abs=1e-9)
    assert Code.FIX_MOSTLY_ERASED not in codes(result.report)


@pytest.mark.parametrize("side", SIDES)
def test_a_fixed_lora_that_is_the_reference_scaled_has_nothing_left(
    tmp_path: Path, side: str
) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1, rank=2), only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", scaled(random_fn(1, rank=2), 3.0), only=SMALL)
    result, out = run_fix(tmp_path, ref, fix, side=side)
    assert result.report.total.before.cosine == pytest.approx(1.0, abs=1e-6)
    assert result.report.total.remaining is not None and result.report.total.remaining < 1e-9
    assert Code.FIX_MOSTLY_ERASED in codes(result.report)
    assert all(float(u.norm()) < 1e-5 for u in dense(out).values())


@pytest.mark.parametrize("side", SIDES)
def test_a_reference_of_another_rank_and_one_with_repeated_directions(
    tmp_path: Path, side: str
) -> None:
    deficient = random_fn(1, rank=1)

    def repeated(module):  # type: ignore[no-untyped-def]
        down, up = deficient(module)
        return torch.cat([down, 2 * down], 0), torch.cat([up, up], 1)  # rank 2 factors, rank 1

    ref = factors_lora(tmp_path, "ref.safetensors", repeated, only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", random_fn(2, rank=5), only=SMALL)
    _, out = run_fix(tmp_path, ref, fix, side=side)
    reference, got = dense(ref), dense(out)
    assert all(
        abs(inner(got[m], reference[m])) <= 1e-6 * float(got[m].norm() * reference[m].norm())
        for m in got
    )


@pytest.mark.parametrize("side", SIDES)
def test_a_reference_module_with_no_update_projects_nothing(tmp_path: Path, side: str) -> None:
    def partly_zero(module):  # type: ignore[no-untyped-def]
        down, up = random_fn(1)(module)
        return (down, up * 0.0) if ".mlp." in module.path else (down, up)

    ref = factors_lora(tmp_path, "ref.safetensors", partly_zero, only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", random_fn(2), only=SMALL)
    result, out = run_fix(tmp_path, ref, fix, side=side)
    want, got = tensors_of(fix), tensors_of(out)
    for key in want:
        if "_mlp_" in key:
            assert torch.equal(got[key], want[key]), key
    assert result.report.counts.copied_no_update == 8
    assert result.report.counts.corrected == 4 * 8


def test_a_reference_with_alpha_zero_has_no_update_either(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=SMALL, alpha=0.0)
    fix = factors_lora(tmp_path, "fix.safetensors", random_fn(2), only=SMALL)
    with pytest.raises(Exception, match="no module in common"):
        run_fix(tmp_path, ref, fix)
