"""The report of the conflict fix: before and after against the compatibility check, the share
that remains, the thresholds, the copied modules and the findings."""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from anima_merger.core.compat_fix_findings import remaining_findings
from anima_merger.core.compat_fix_thresholds import LOW_REMAINING, SAME_SEED_MEASURE
from anima_merger.core.compat_types import PairMeasures
from anima_merger.core.safety_types import Code, Level, Reliability
from tests.unit.compat_fix_helpers import (
    block_of,
    changed_suffix,
    codes,
    dense,
    dense_remaining,
    finding_text,
    first_blocks,
    lora_with_extras,
    run_fix,
    tensors_of,
    two_loras,
)
from tests.unit.compat_helpers import factors_lora, only_pair, random_fn, run_paths
from tests.unit.epochs_helpers import scaled

SMALL = first_blocks(4)


def in_block(block: int) -> Callable[[str], bool]:
    return lambda module: block_of(module) == block


FIELDS = (
    "modules",
    "norm_a",
    "norm_b",
    "cosine",
    "overlap",
    "chance",
    "overlap_adjusted",
    "strength_ratio",
)


def same_measures(got: PairMeasures, want: PairMeasures) -> None:
    for name in FIELDS:
        a, b = getattr(got, name), getattr(want, name)
        assert (a is None) == (b is None), name
        if a is not None:
            assert a == pytest.approx(b, rel=1e-9, abs=1e-9), name


def test_before_and_after_are_what_the_compatibility_check_says(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=SMALL, alpha=1.5)
    result, out = run_fix(tmp_path, ref, fix, amount=0.6)
    report = result.report
    before, after = only_pair(run_paths(ref, fix)), only_pair(run_paths(ref, out))
    same_measures(report.total.before, before.total)
    same_measures(report.total.after, after.total)
    assert len(report.by_block) == 28
    for row, want_before, want_after in zip(
        report.by_block, before.blocks, after.blocks, strict=True
    ):
        assert row.block == want_before.block
        same_measures(row.cell.before, want_before.measures)
        same_measures(row.cell.after, want_after.measures)
    names = {c.component: c.cell for c in report.by_component}
    for comp_before, comp_after in zip(before.components, after.components, strict=True):
        same_measures(names[comp_before.component].before, comp_before.measures)
        same_measures(names[comp_before.component].after, comp_after.measures)


def test_modules_only_in_the_reference_count_in_the_strength_like_in_the_check(
    tmp_path: Path,
) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=first_blocks(6))
    fix = factors_lora(tmp_path, "fix.safetensors", random_fn(2), only=SMALL)
    result, out = run_fix(tmp_path, ref, fix)
    same_measures(result.report.total.before, only_pair(run_paths(ref, fix)).total)
    same_measures(result.report.total.after, only_pair(run_paths(ref, out)).total)
    total = result.report.total
    assert total.before.norm_a > 0.0
    assert total.after.norm_a == pytest.approx(total.before.norm_a, rel=1e-12)  # not corrected


def test_the_share_that_remains_is_the_dense_energy_ratio_in_total_and_per_block(
    tmp_path: Path,
) -> None:
    ref, fix = two_loras(tmp_path, only=SMALL, alpha=1.5)
    result, out = run_fix(tmp_path, ref, fix, amount=0.8)
    before, after = dense(fix), dense(out)
    report = result.report
    assert report.total.remaining == pytest.approx(
        dense_remaining(before, after, lambda m: True), rel=1e-4
    )
    for row in report.by_block[:4]:
        want = dense_remaining(before, after, in_block(row.block))
        assert row.cell.remaining == pytest.approx(want, rel=1e-4)
    for row in report.by_block[4:]:
        assert row.cell.remaining is None
        assert row.cell.energy_before == 0.0
    energy = sum(float((u**2).sum()) for u in before.values())
    assert report.total.energy_before == pytest.approx(energy, rel=1e-5)


def test_a_component_row_has_its_own_share(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=SMALL)
    result, out = run_fix(tmp_path, ref, fix)
    before, after = dense(fix), dense(out)
    rows = {row.component: row.cell for row in result.report.by_component}
    assert set(rows) >= {"self_attn", "cross_attn", "mlp", "adaln"}
    want = dense_remaining(before, after, lambda m: ".mlp." in m)
    assert rows["mlp"].remaining == pytest.approx(want, rel=1e-4)


def test_the_limit_is_0_40_and_only_a_share_under_it_warns() -> None:
    assert LOW_REMAINING == 0.40
    for share in (0.0, 0.2, 0.3999):
        found = remaining_findings(Path("/a/fix.safetensors"), share, {}, "output")
        assert [f.code for f in found] == [Code.FIX_MOSTLY_ERASED], share
    for ok in (0.40, 0.4001, 1.0, None):
        assert remaining_findings(Path("/a/fix.safetensors"), ok, {}, "input") == ()


def test_a_block_under_the_limit_is_listed_and_one_at_the_limit_is_not() -> None:
    shares = {1: 0.39, 2: 0.40, 3: 0.0, 4: None, 5: 0.9}
    (found,) = remaining_findings(Path("/a/fix.safetensors"), 0.9, shares, "output")
    assert found.code is Code.FIX_BLOCKS_LOW and found.reliability is Reliability.TO_VERIFY
    assert "blocks 1, 3" in found.message and "40%" in found.message
    many = {n: 0.0 for n in range(30)}
    (cut,) = remaining_findings(Path("/a/fix.safetensors"), 0.9, many, "output")
    assert "and 18 more" in cut.message


def test_a_lora_that_is_mostly_the_reference_gets_the_strong_warning(tmp_path: Path) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1, rank=2), only=SMALL)
    fix = factors_lora(tmp_path, "fix.safetensors", scaled(random_fn(1, rank=2), 2.0), only=SMALL)
    report = run_fix(tmp_path, ref, fix)[0].report
    text = finding_text(report, Code.FIX_MOSTLY_ERASED)
    assert "mostly the same thing" in text and "two epochs of one training" in text
    assert "trained from the same starting point" in text and "same seed" in text
    assert "Lower the amount, or remove fewer directions with the directions option" in text
    assert "choose one of the two LoRAs instead of using both" in text
    assert "Try the output side" not in text  # this fix already is on the output side
    assert "fix.safetensors" in text
    (found,) = [f for f in report.findings if f.code is Code.FIX_MOSTLY_ERASED]
    assert found.level is Level.WARNING and found.reliability is Reliability.TO_VERIFY
    assert report.low_blocks == (0, 1, 2, 3)
    assert "blocks 0, 1, 2, 3" in finding_text(report, Code.FIX_BLOCKS_LOW)


def test_the_input_side_is_told_to_try_the_output_side_when_little_remains() -> None:
    (found,) = remaining_findings(Path("/a/fix.safetensors"), 0.1, {}, "input")
    assert found.code is Code.FIX_MOSTLY_ERASED and found.reliability is Reliability.TO_VERIFY
    assert "Try the output side (the default: on LoRAs trained" in found.message
    assert SAME_SEED_MEASURE in found.message


def test_the_reliability_note_says_what_is_certain_and_what_is_to_verify(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=SMALL)
    note = run_fix(tmp_path, ref, fix)[0].report.reliability_note
    assert "measured on the weights and are certain" in note
    assert "to verify on Anima" in note and "SDXL" in note and "rank 8" in note


def test_a_healthy_pair_has_no_warning_about_the_share(tmp_path: Path) -> None:
    ref, fix = two_loras(tmp_path, only=SMALL)
    report = run_fix(tmp_path, ref, fix)[0].report
    assert Code.FIX_MOSTLY_ERASED not in codes(report) and Code.FIX_BLOCKS_LOW not in codes(report)
    assert report.low_blocks == ()
    assert report.total.remaining is not None and report.total.remaining > LOW_REMAINING


def test_modules_only_in_the_fixed_lora_are_copied_bit_identical_with_a_finding(
    tmp_path: Path,
) -> None:
    ref = factors_lora(tmp_path, "ref.safetensors", random_fn(1), only=first_blocks(2))
    fix = factors_lora(tmp_path, "fix.safetensors", random_fn(2), only=SMALL, alpha=2.0)
    result, out = run_fix(tmp_path, ref, fix)
    want, got = tensors_of(fix), tensors_of(out)
    extra = [k for k in want if any(f"_blocks_{n}_" in k for n in (2, 3))]
    assert extra and all(torch.equal(got[k], want[k]) for k in extra)
    assert result.report.counts.copied_only_fixed == 20
    assert result.report.counts.corrected == 20
    text = finding_text(result.report, Code.FIX_COPIED_ONLY_FIXED)
    assert "20 modules of this LoRA are not in the reference" in text
    assert "copied (converted if the precision is different)" in text
    assert result.report.total.remaining is not None


def test_text_encoder_modules_are_copied_bit_identical_with_a_finding(tmp_path: Path) -> None:
    ref, fix = two_loras(
        tmp_path,
        only=lambda m: m.text_encoder or block_of(m.path) == 0,
        text_encoder=True,
        alpha=1.0,
    )
    result, out = run_fix(tmp_path, ref, fix)
    want, got = tensors_of(fix), tensors_of(out)
    te = [k for k in want if k.startswith("lora_te_")]
    assert te and all(torch.equal(got[k], want[k]) for k in te)
    assert result.report.counts.copied_text_encoder == len(te) // 3
    found = [f for f in result.report.findings if f.code is Code.FIX_COPIED_TEXT_ENCODER]
    assert len(found) == 1 and "text encoder modules" in found[0].message
    assert found[0].reliability is Reliability.CERTAIN


@pytest.mark.parametrize("side", ["output", "input"])
def test_only_the_chosen_blocks_change(tmp_path: Path, side: str) -> None:
    ref, fix = two_loras(tmp_path, only=SMALL, alpha=1.5)
    result, out = run_fix(tmp_path, ref, fix, blocks={1, 2}, side=side)
    want, got = tensors_of(fix), tensors_of(out)
    for key in want:
        block = int(key.split("_blocks_")[1].split("_")[0])
        same = torch.equal(got[key], want[key])
        assert same == (block not in (1, 2) or not key.endswith(changed_suffix(side))), key
    counts = result.report.counts
    assert (counts.corrected, counts.copied_outside_blocks) == (20, 20)
    assert result.report.blocks == (1, 2)
    assert "20 modules outside the chosen blocks" in finding_text(
        result.report, Code.FIX_COPIED_OUTSIDE_BLOCKS
    )
    rows = {row.block: row.cell for row in result.report.by_block}
    assert rows[0].remaining == 1.0 and rows[3].remaining == 1.0
    assert rows[1].remaining is not None and rows[1].remaining < 1.0


def test_modules_outside_the_main_blocks_follow_the_blocks_option(tmp_path: Path) -> None:
    ref = lora_with_extras(tmp_path, "ref.safetensors", 1)
    fix = lora_with_extras(tmp_path, "fix.safetensors", 2)
    everywhere = run_fix(tmp_path, ref, fix, name="a.safetensors")[0].report
    only_zero = run_fix(tmp_path, ref, fix, name="b.safetensors", blocks={0})[0].report
    assert everywhere.counts.corrected == 24 and everywhere.counts.copied_outside_blocks == 0
    assert only_zero.counts.corrected == 10 and only_zero.counts.copied_outside_blocks == 14
    groups = {row.component for row in everywhere.by_component}
    assert {"llm_adapter", "x_embedder", "final_layer"} <= groups
    rows = {row.component: row.cell for row in only_zero.by_component}
    assert rows["llm_adapter"].remaining == 1.0
    assert rows["llm_adapter"].before.cosine is not None
