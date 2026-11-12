"""The traffic light: thresholds, significant blocks, reasons and the words of a verdict."""

from pathlib import Path

import pytest

from anima_merger.core import compat_verdict as verdict
from anima_merger.core.compat_types import Light
from tests.synthetic import LoraModule
from tests.unit.compat_helpers import (
    FactorFn,
    Factors,
    factors_lora,
    only_pair,
    pattern_fn,
    random_fn,
    run_paths,
)


def test_the_thresholds_are_the_named_constants_of_the_design() -> None:
    assert (verdict.COSINE_YELLOW_FROM, verdict.COSINE_RED_ABOVE) == (0.2, 0.5)
    assert (verdict.OVERLAP_YELLOW_FROM, verdict.OVERLAP_RED_ABOVE) == (0.3, 0.6)
    assert (verdict.STRENGTH_YELLOW_FROM, verdict.STRENGTH_RED_ABOVE) == (1.5, 2.5)


@pytest.mark.parametrize(
    ("value", "light"),
    [
        (0.0, Light.GREEN),
        (0.19, Light.GREEN),
        (0.2, Light.YELLOW),
        (0.5, Light.YELLOW),
        (0.51, Light.RED),
        (-0.19, Light.GREEN),
        (-0.3, Light.YELLOW),
        (-0.51, Light.RED),
        (-1.0, Light.RED),
    ],
)
def test_the_cosine_light_follows_its_size(value: float, light: Light) -> None:
    assert verdict.cosine_light(value) is light


@pytest.mark.parametrize(
    ("value", "light"),
    [
        (0.0, Light.GREEN),
        (0.29, Light.GREEN),
        (0.3, Light.YELLOW),
        (0.6, Light.YELLOW),
        (0.61, Light.RED),
    ],
)
def test_the_overlap_light(value: float, light: Light) -> None:
    assert verdict.overlap_light(value) is light


@pytest.mark.parametrize(
    ("value", "light"),
    [
        (1.0, Light.GREEN),
        (1.49, Light.GREEN),
        (1.5, Light.YELLOW),
        (2.5, Light.YELLOW),
        (2.6, Light.RED),
    ],
)
def test_the_strength_light(value: float, light: Light) -> None:
    assert verdict.strength_light(value) is light


def test_a_measure_that_is_not_there_has_no_light() -> None:
    assert verdict.cosine_light(None) is None
    assert verdict.overlap_light(None) is None
    assert verdict.strength_light(None) is None


def test_a_block_is_significant_from_half_of_the_even_share() -> None:
    assert verdict.is_significant((0.5 / 28, 0.5 / 28), 28)
    assert not verdict.is_significant((0.5 / 28, 0.5 / 28 - 1e-9), 28)
    assert verdict.is_significant((0.0125, 0.0125), 40)
    assert not verdict.is_significant((0.01, 0.01), 40)
    assert verdict.is_significant((0.01, 0.01), 52)  # the even share is smaller with more blocks


def test_block_numbers_are_written_with_runs_joined() -> None:
    assert verdict.block_ranges([21, 14, 15, 16, 17, 18]) == "14-18, 21"
    assert verdict.block_ranges([3]) == "3"


def conflict_in(blocks: range, other: int | None = None) -> tuple[FactorFn, FactorFn]:
    """(fn of A, fn of B): equal in `blocks`, orthogonal elsewhere."""
    a, b_same, b_orth = (
        pattern_fn([0, 1], [0, 1]),
        pattern_fn([0, 1], [0, 1]),
        pattern_fn([2, 3], [2, 3]),
    )

    def block_of(module: LoraModule) -> int:
        return int(module.path.split(".")[1])

    def b(module: LoraModule) -> Factors:
        return (b_same if block_of(module) in blocks else b_orth)(module)

    return a, b


def test_a_conflict_in_some_blocks_lights_the_pair_and_names_the_blocks(tmp_path: Path) -> None:
    fn_a, fn_b = conflict_in(range(14, 19))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    pair = only_pair(run_paths(a, b))
    cosine = next(r for r in pair.reasons if r.measure == "cosine")
    assert cosine.light is Light.RED
    assert cosine.blocks == (14, 15, 16, 17, 18)
    assert cosine.value == pytest.approx(1.0, abs=1e-6)
    assert "blocks 14-18" in cosine.text
    assert pair.light is Light.RED
    for row in pair.blocks:
        expected = Light.RED if 14 <= row.block <= 18 else Light.GREEN
        assert row.cosine_light is expected, row.block
        assert row.significant is True


def test_a_conflict_in_a_block_where_one_lora_has_almost_nothing_does_not_light(
    tmp_path: Path,
) -> None:
    orth_a, orth_b = pattern_fn([0, 1], [0, 1]), pattern_fn([2, 3], [2, 3])
    tiny_same = pattern_fn([0, 1], [0, 1], values=(0.001, 0.001))

    def a_fn(module: LoraModule) -> Factors:
        return orth_a(module)

    def b_fn(module: LoraModule) -> Factors:
        return (tiny_same if module.path.startswith("blocks.3.") else orth_b)(module)

    a = factors_lora(tmp_path, "a.safetensors", a_fn)
    b = factors_lora(tmp_path, "b.safetensors", b_fn)
    pair = only_pair(run_paths(a, b))
    block = pair.blocks[3]
    assert block.significant is False
    assert block.cosine_light is None
    assert block.measures.cosine == pytest.approx(1.0, abs=1e-6)  # measured, but not judged
    assert pair.light is Light.GREEN


def test_every_verdict_says_what_is_certain_and_what_is_to_verify(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", pattern_fn([0, 1], [0, 1]))
    b = factors_lora(tmp_path, "b.safetensors", pattern_fn([2, 3], [2, 3]))
    c = factors_lora(tmp_path, "c.safetensors", random_fn(1))
    green = only_pair(run_paths(a, b)).verdict
    red = only_pair(run_paths(a, a)).verdict
    for text in (green, red):
        assert "measures are certain" in text
        assert "to verify on Anima" in text
        assert "does not mean the LoRAs are of different concepts" in text
        assert "0.08" in text
    assert "no sign of conflict" in green
    assert "red light" in red
    assert only_pair(run_paths(a, c)).verdict.count("to verify on Anima") >= 1


def test_the_report_light_is_the_worst_of_the_pairs(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", pattern_fn([0, 1], [0, 1]))
    b = factors_lora(tmp_path, "b.safetensors", pattern_fn([2, 3], [2, 3]))
    same = factors_lora(tmp_path, "same.safetensors", pattern_fn([0, 1], [0, 1]))
    report = run_paths(a, b, same)
    lights = {(p.a, p.b): p.light for p in report.pairs}
    assert lights == {(0, 1): Light.GREEN, (0, 2): Light.RED, (1, 2): Light.GREEN}
    assert report.light is Light.RED
    assert {r.pair for r in report.reasons if r.pair is not None} == {(0, 2)}


def test_three_loras_together_are_judged_on_their_summed_strength(tmp_path: Path) -> None:
    from tests.unit.test_compat_advice import correlated_three

    report = run_paths(*correlated_three(tmp_path))
    assert report.combined.strength_ratio == pytest.approx((3 + 6 * 0.08) ** 0.5, abs=1e-6)
    assert report.combined.light is Light.YELLOW
    assert report.light is Light.YELLOW
    assert all(pair.light is Light.GREEN for pair in report.pairs)
    (reason,) = report.reasons
    assert reason.pair is None
    assert (reason.measure, reason.light) == ("strength", Light.YELLOW)
    assert reason.value == pytest.approx((3 + 6 * 0.08) ** 0.5, abs=1e-6)
    assert reason.blocks == tuple(range(28))
    assert "All the LoRAs together" in reason.text
    assert all(row.light is Light.YELLOW for row in report.combined.blocks)


@pytest.mark.parametrize("count", [3, 8])
def test_orthogonal_loras_stay_green_together_whatever_their_number(
    tmp_path: Path, count: int
) -> None:
    paths = [
        factors_lora(tmp_path, f"l{i}.safetensors", pattern_fn([i], [0], (1.0,)))
        for i in range(count)
    ]
    report = run_paths(*paths)
    assert report.combined.strength_ratio == pytest.approx(count**0.5, abs=1e-6)
    assert report.combined.light is Light.GREEN
    assert report.light is Light.GREEN
    assert report.reasons == ()


def test_three_parallel_loras_are_red_through_their_pairs_and_yellow_as_a_sum(
    tmp_path: Path,
) -> None:
    paths = [
        factors_lora(tmp_path, f"l{i}.safetensors", pattern_fn([0, 1], [0, 1])) for i in range(3)
    ]
    report = run_paths(*paths)
    assert report.light is Light.RED
    assert all(pair.light is Light.RED for pair in report.pairs)
    assert report.combined.strength_ratio == pytest.approx(3.0, abs=1e-6)
    assert report.combined.light is Light.YELLOW  # the limits are 1.5 and 2.5 times sqrt(3 / 2)


def test_two_loras_have_no_separate_reason_for_their_sum(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", pattern_fn([0, 1], [0, 1]))
    b = factors_lora(tmp_path, "b.safetensors", pattern_fn([0, 1], [0, 1]))
    report = run_paths(a, b)
    assert all(reason.pair == (0, 1) for reason in report.reasons)


def test_the_overlap_above_chance_is_clamped_and_needs_both_numbers() -> None:
    assert verdict.adjusted_overlap(None, 0.5) is None
    assert verdict.adjusted_overlap(0.5, None) is None
    assert verdict.adjusted_overlap(0.7, 1.0) == 0.0  # full rank: everything overlaps by chance
    assert verdict.adjusted_overlap(0.2, 0.5) == 0.0
    assert verdict.adjusted_overlap(0.75, 0.5) == pytest.approx(0.5)
    assert verdict.adjusted_overlap(1.0, 0.25) == 1.0


def test_the_sum_limits_scale_with_the_number_of_loras() -> None:
    assert verdict.sum_factor(2) == 1.0
    assert verdict.sum_factor(8) == 2.0
    assert verdict.strength_light(1.7, verdict.sum_factor(3)) is Light.GREEN
    assert verdict.strength_light(1.7) is Light.YELLOW
