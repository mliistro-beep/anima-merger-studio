"""Signs of overcooking and candidate epochs."""

import math
from pathlib import Path

import pytest

from anima_merger.core.compat_epochs_candidates import pick_candidates
from anima_merger.core.compat_epochs_signals import (
    VERIFY,
    concentration_signal,
    growth_signal,
)
from anima_merger.core.compat_epochs_thresholds import (
    CONCENTRATION_FACTOR,
    FINAL_STRENGTH_BELOW,
    GROWTH_LIMIT,
    SAME_DIRECTION_COSINE,
    SMALL_MOVEMENT,
    STABLE_DIRECTION_COSINE,
)
from anima_merger.core.compat_epochs_types import (
    GROWTH_PER_1000_STEPS,
    GROWTH_PER_EPOCH,
    EpochBlockRow,
    EpochRow,
    EpochSignal,
)
from anima_merger.core.io import read_header
from anima_merger.core.safety_types import Reliability
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_helpers import random_fn
from tests.unit.epochs_helpers import (
    coefficient_epochs,
    compare,
    entries_of,
    mix,
    scaled,
    write_epochs,
)

PER_EPOCH_TEXT = (
    "per epoch (the step counts are not known or do not increase, so the limit of 15% treats an "
    "epoch as about 1000 steps)"
)
BLOCKS = 28
EVEN_SHARE_FLOOR = 0.5 / BLOCKS


def kinds(report) -> list[str]:  # type: ignore[no-untyped-def]
    return [s.kind for s in report.signals]


def row(
    position: int,
    *,
    cosine_final: float | None,
    movement: float | None = None,
    cosine_previous: float | None = 1.0,
    growth: float | None = None,
    growth_unit: str | None = GROWTH_PER_EPOCH,
    equivalent: float | None = 0.9,
) -> EpochRow:
    return EpochRow(
        position,
        f"e{position}",
        position + 1,
        None,
        1.0,
        0.0,
        growth,
        growth_unit if growth is not None else None,
        movement,
        cosine_previous if position else None,
        cosine_final,
        equivalent,
        None,
    )


def signal(*epochs: int) -> EpochSignal:
    return EpochSignal("growth_without_direction", epochs, (), 1.0, "text", Reliability.TO_VERIFY)


def block_row(block: int, first: float, last: float) -> EpochBlockRow:
    return EpochBlockRow(block, (1.0, 1.0), (first, last))


def test_the_limits_are_those_of_the_spec() -> None:
    assert (GROWTH_LIMIT, STABLE_DIRECTION_COSINE, SMALL_MOVEMENT) == (0.15, 0.95, 0.10)
    assert (SAME_DIRECTION_COSINE, CONCENTRATION_FACTOR) == (0.99, 1.5)
    assert FINAL_STRENGTH_BELOW == 0.95


# -- signal a: growth without a new direction ------------------------------------------------


def test_growth_without_a_new_direction_fires_above_the_limit(tmp_path: Path) -> None:
    report = compare(entries_of(coefficient_epochs(tmp_path, [1.0, 1.1, 1.3, 1.6])))
    (signal_found,) = [s for s in report.signals if s.kind == "growth_without_direction"]
    assert signal_found.epochs == (2, 3)
    assert signal_found.blocks == ()
    assert signal_found.reliability is Reliability.TO_VERIFY
    assert signal_found.value == pytest.approx(1.6 / 1.3 - 1, abs=1e-5)
    assert VERIFY in signal_found.text
    assert PER_EPOCH_TEXT in signal_found.text
    assert "up to 23% " + PER_EPOCH_TEXT in signal_found.text
    assert kinds(report) == ["growth_without_direction"]


def test_growth_below_the_limit_does_not_fire(tmp_path: Path) -> None:
    report = compare(entries_of(coefficient_epochs(tmp_path, [1.0, 1.1, 1.2, 1.3])))
    assert report.signals == ()


def test_growth_per_1000_steps_is_the_one_compared_when_every_epoch_has_steps(
    tmp_path: Path,
) -> None:
    slow = compare(entries_of(coefficient_epochs(tmp_path, [1.0, 1.4], steps=[1000, 5000])))
    assert slow.signals == ()
    (fast_dir := tmp_path / "fast").mkdir()
    fast = compare(entries_of(coefficient_epochs(fast_dir, [1.0, 1.4], steps=[1000, 1100])))
    (fast_signal,) = fast.signals
    assert fast_signal.kind == "growth_without_direction"
    assert fast_signal.value == pytest.approx(0.4 / 100 * 1000, abs=1e-4)
    assert "per 1000 steps (limit 15%)" in fast_signal.text
    assert "treats an epoch" not in fast_signal.text


def test_with_unknown_steps_the_signal_says_it_counts_an_epoch_as_1000_steps(
    tmp_path: Path,
) -> None:
    report = compare(entries_of(coefficient_epochs(tmp_path, [1.0, 1.4], steps=[1000, None])))
    (found,) = report.signals
    assert report.epochs[1].growth_unit == GROWTH_PER_EPOCH
    assert PER_EPOCH_TEXT in found.text


def test_growth_with_a_new_direction_is_not_the_signal(tmp_path: Path) -> None:
    paths = write_epochs(tmp_path, [mix(1, 2, 1.0, 0.0), mix(1, 2, 1.0, 2.0)])
    report = compare(entries_of(paths))
    assert report.epochs[1].growth is not None
    assert report.epochs[1].growth > GROWTH_LIMIT
    assert report.epochs[1].cosine_previous is not None
    assert report.epochs[1].cosine_previous < SAME_DIRECTION_COSINE
    assert "growth_without_direction" not in kinds(report)


def test_fast_growth_in_the_first_epochs_before_the_final_direction_is_not_the_signal(
    tmp_path: Path,
) -> None:
    # Three epochs grow by 50% each in one direction; the final epoch goes elsewhere.
    fns = [
        mix(1, 2, 1.0, 0.0),
        mix(1, 2, 1.5, 0.0),
        mix(1, 2, 2.25, 0.0),
        mix(1, 2, 2.25, 5.0),
    ]
    report = compare(entries_of(write_epochs(tmp_path, fns)))
    assert [r.growth is not None and r.growth > GROWTH_LIMIT for r in report.epochs[1:3]] == [
        True,
        True,
    ]
    assert [
        r.cosine_previous is not None and r.cosine_previous > 0.99 for r in report.epochs[1:3]
    ] == [
        True,
        True,
    ]
    assert "growth_without_direction" not in kinds(report)


def test_growth_after_the_direction_is_final_counts_from_that_epoch(tmp_path: Path) -> None:
    # Epoch 0 has another direction; epochs 1 to 3 are the final direction and grow 50% a step.
    fns = [
        mix(1, 2, 1.0, 0.0),
        mix(1, 2, 0.2, 1.0),
        mix(1, 2, 0.3, 1.5),
        mix(1, 2, 0.45, 2.25),
    ]
    report = compare(entries_of(write_epochs(tmp_path, fns)))
    (found,) = [s for s in report.signals if s.kind == "growth_without_direction"]
    assert found.epochs == (2, 3)


def test_a_step_counts_only_from_the_first_epoch_that_has_the_final_direction() -> None:
    rows = [
        row(0, cosine_final=0.5),
        row(1, cosine_final=0.97, growth=0.4, cosine_previous=0.995),
        row(2, cosine_final=1.0, growth=0.3, cosine_previous=1.0),
    ]
    found = growth_signal(rows)
    assert found is not None
    assert found.epochs == (2,)
    assert found.value == 0.3


def test_the_signal_cannot_fire_when_the_first_final_direction_is_the_final_epoch() -> None:
    rows = [
        row(0, cosine_final=0.5),
        row(1, cosine_final=0.6, growth=0.5, cosine_previous=0.999),
        row(2, cosine_final=1.0, growth=0.5, cosine_previous=0.999),
    ]
    assert growth_signal(rows) is None


def test_the_signal_cannot_fire_when_the_final_direction_is_unknown() -> None:
    rows = [
        row(0, cosine_final=None),
        row(1, cosine_final=None, growth=0.5, cosine_previous=1.0),
    ]
    assert growth_signal(rows) is None


def test_a_missing_previous_cosine_does_not_count_as_the_same_direction() -> None:
    rows = [
        row(0, cosine_final=1.0),
        row(1, cosine_final=1.0, growth=0.5, cosine_previous=None),
    ]
    assert growth_signal(rows) is None


def test_the_unit_of_the_text_follows_the_rows() -> None:
    rows = [
        row(0, cosine_final=1.0),
        EpochRow(1, "e1", 2, 200, 1.0, 0.0, 0.5, GROWTH_PER_1000_STEPS, 0.1, 1.0, 1.0, 1.0, None),
    ]
    found = growth_signal(rows)
    assert found is not None
    assert "up to 50% per 1000 steps (limit 15%)" in found.text


# -- signal b: concentrated growth -----------------------------------------------------------


def test_growth_in_one_block_names_that_block(tmp_path: Path) -> None:
    base = random_fn(1)
    fns = [base, scaled(base, 3.0, lambda p: p.startswith("blocks.5."))]
    report = compare(entries_of(write_epochs(tmp_path, fns)))
    (found,) = [s for s in report.signals if s.kind == "concentrated_growth"]
    assert (found.epochs, found.blocks) == ((1,), (5,))
    assert found.value > CONCENTRATION_FACTOR
    assert found.reliability is Reliability.TO_VERIFY
    assert "The share of the blocks 5 in the update rises by up to" in found.text
    assert VERIFY in found.text
    assert "growth_without_direction" not in kinds(report)


def test_even_growth_is_not_concentrated(tmp_path: Path) -> None:
    report = compare(entries_of(coefficient_epochs(tmp_path, [1.0, 1.05])))
    assert report.signals == ()


def test_a_block_with_no_update_in_the_first_epoch_is_concentrated_growth(tmp_path: Path) -> None:
    base = random_fn(1)
    fns = [scaled(base, 0.0, lambda p: p.startswith("blocks.5.")), base]
    report = compare(entries_of(write_epochs(tmp_path, fns)))
    assert report.epochs[0].norm > 0
    assert report.blocks[5].shares[0] == 0.0
    found = [s for s in report.signals if s.kind == "concentrated_growth"]
    assert [(s.epochs, s.blocks) for s in found] == [((1,), (5,))]
    assert math.isfinite(found[0].value)
    assert found[0].value >= CONCENTRATION_FACTOR
    assert "The blocks 5 had almost no update in" in found[0].text
    assert "times" not in found[0].text
    assert "inf" not in found[0].text


def test_a_block_with_almost_no_update_never_gets_a_ratio_from_that_share(tmp_path: Path) -> None:
    base = random_fn(1)
    fns = [scaled(base, 0.001, lambda p: p.startswith("blocks.5.")), base]
    report = compare(entries_of(write_epochs(tmp_path, fns)))
    assert 0.0 < report.blocks[5].shares[0] < EVEN_SHARE_FLOOR
    found = [s for s in report.signals if s.kind == "concentrated_growth"]
    assert [(s.epochs, s.blocks) for s in found] == [((1,), (5,))]
    assert found[0].value < 5.0  # not the ratio of the near-zero share (about a million)
    assert "times" not in found[0].text


def test_blocks_with_a_ratio_and_blocks_from_nothing_are_both_named(tmp_path: Path) -> None:
    base = random_fn(1)
    fns = [
        scaled(base, 0.0, lambda p: p.startswith("blocks.5.")),
        scaled(base, 2.0, lambda p: p.startswith("blocks.9.")),
    ]
    report = compare(entries_of(write_epochs(tmp_path, fns)))
    (found,) = [s for s in report.signals if s.kind == "concentrated_growth"]
    assert found.blocks == (5, 9)
    assert "The share of the blocks 9 in the update rises by up to" in found.text
    assert "blocks 5 had almost no update in" in found.text


def test_the_ratio_is_measured_against_the_smallest_significant_share() -> None:
    rows = [row(0, cosine_final=1.0), row(1, cosine_final=1.0)]
    found = concentration_signal(rows, [block_row(3, 0.01, 0.05)], BLOCKS)
    assert found is not None
    assert found.blocks == (3,)
    assert found.value == pytest.approx(0.05 / EVEN_SHARE_FLOOR)
    assert "times" not in found.text


def test_a_share_that_is_zero_in_the_first_epoch_has_a_finite_value() -> None:
    rows = [row(0, cosine_final=1.0), row(1, cosine_final=1.0)]
    found = concentration_signal(rows, [block_row(3, 0.0, 0.05)], BLOCKS)
    assert found is not None
    assert found.value == pytest.approx(0.05 / EVEN_SHARE_FLOOR)


def test_a_last_share_that_is_not_significant_is_never_flagged() -> None:
    rows = [row(0, cosine_final=1.0), row(1, cosine_final=1.0)]
    assert concentration_signal(rows, [block_row(3, 0.0, 0.01)], BLOCKS) is None
    assert concentration_signal(rows, [block_row(3, 0.001, 0.01)], BLOCKS) is None


def test_a_rise_from_nothing_to_a_share_just_over_the_floor_is_not_a_concentration() -> None:
    rows = [row(0, cosine_final=1.0), row(1, cosine_final=1.0)]
    just_over = EVEN_SHARE_FLOOR * 1.2
    assert concentration_signal(rows, [block_row(3, 0.0, just_over)], BLOCKS) is None


def test_a_significant_first_share_uses_its_own_ratio_and_the_limit_is_inclusive() -> None:
    rows = [row(0, cosine_final=1.0), row(1, cosine_final=1.0)]
    at_limit = concentration_signal(rows, [block_row(3, 0.02, 0.03)], BLOCKS)
    assert at_limit is not None
    assert at_limit.value == pytest.approx(1.5)
    assert "rises by up to 1.5 times" in at_limit.text
    assert concentration_signal(rows, [block_row(3, 0.02, 0.0299)], BLOCKS) is None


def test_the_signal_starts_at_the_first_epoch_where_the_ratio_is_reached() -> None:
    rows = [row(k, cosine_final=1.0) for k in range(3)]
    blocks = [EpochBlockRow(3, (1.0, 1.0, 1.0), (0.02, 0.025, 0.04))]
    found = concentration_signal(rows, blocks, BLOCKS)
    assert found is not None
    assert found.epochs == (2,)
    assert "(from e2 on)" in found.text


# -- the update over the base is a number, not a signal ---------------------------------------


def test_the_update_over_the_base_is_a_plain_number_with_no_judgement(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path, dtype="F32", seed=3)
    (tmp_path / "q").mkdir()
    paths = coefficient_epochs(tmp_path / "q", [500.0, 500.0])
    report = compare(entries_of(paths), base=read_header(ckpt))
    assert report.base_given
    first, second = (r.relative_to_base for r in report.epochs)
    assert first is not None and first > 0.25
    assert second == pytest.approx(first, rel=1e-6)
    assert report.signals == ()


def test_without_a_base_there_is_no_relative_to_base(tmp_path: Path) -> None:
    report = compare(entries_of(coefficient_epochs(tmp_path, [1.0, 2.0])))
    assert not report.base_given
    assert [r.relative_to_base for r in report.epochs] == [None, None]


# -- the candidates --------------------------------------------------------------------------


def test_after_a_rotation_the_first_candidate_is_the_epoch_where_it_stops(tmp_path: Path) -> None:
    fns = [
        mix(1, 2, 1.0, 0.0),
        mix(1, 2, 0.6, 0.8),
        mix(1, 2, 0.2, 1.0),
        mix(1, 2, 0.204, 1.02),
        mix(1, 2, 0.22, 1.1),
    ]
    report = compare(entries_of(write_epochs(tmp_path, fns)))
    rows = report.epochs
    assert rows[1].cosine_final is not None and rows[1].cosine_final < 0.95
    assert rows[2].cosine_final is not None and rows[2].cosine_final >= 0.95
    assert rows[3].movement is not None and rows[3].movement < 0.10
    first, last = report.candidates[0], report.candidates[-1]
    assert (first.position, first.name, first.epoch) == (2, rows[2].name, 3)
    assert first.reliability is Reliability.TO_VERIFY
    assert "previews" in first.reason
    assert first.suggested_strength is None
    assert (last.position, last.name) == (4, rows[4].name)
    assert last.suggested_strength == pytest.approx(rows[2].strength_equivalent_final, rel=1e-6)
    assert [c.position for c in report.candidates] == sorted(
        {c.position for c in report.candidates}
    )


def test_the_last_epoch_before_the_first_signal_is_a_candidate(tmp_path: Path) -> None:
    report = compare(entries_of(coefficient_epochs(tmp_path, [1.0, 1.0, 1.05, 1.5, 1.9])))
    assert [c.position for c in report.candidates] == [0, 2, 4]
    assert report.candidates[2].suggested_strength == pytest.approx(1 / 1.9, rel=1e-5)
    assert report.candidates[1].suggested_strength is None
    assert "before the first sign of overcooking" in report.candidates[1].reason


def test_the_final_candidate_needs_a_final_epoch_that_only_got_stronger(tmp_path: Path) -> None:
    # Epoch 1 is already in the final direction (cosine 0.989); the final epoch turned 0.15 rad
    # from epoch 2, so it did not only get stronger (cosine with the previous one 0.989).
    fns = [
        mix(1, 2, 0.0, 1.0),
        mix(1, 2, 1.0, 0.0),
        mix(1, 2, 1.0, 0.0),
        mix(1, 2, math.cos(0.15), math.sin(0.15)),
    ]
    report = compare(entries_of(write_epochs(tmp_path, fns)))
    assert report.epochs[1].cosine_final is not None
    assert report.epochs[1].cosine_final >= STABLE_DIRECTION_COSINE
    assert report.epochs[3].cosine_previous is not None
    assert report.epochs[3].cosine_previous < SAME_DIRECTION_COSINE
    assert [(c.position, c.suggested_strength) for c in report.candidates] == [(1, None)]


def test_a_candidate_found_twice_is_listed_once_with_both_reasons() -> None:
    rows = [
        row(0, cosine_final=0.5),
        row(1, cosine_final=0.97, movement=0.5),
        row(2, cosine_final=0.99, movement=0.05),
        row(3, cosine_final=1.0, movement=0.5),
    ]
    found = pick_candidates(rows, [signal(2)])
    assert [c.position for c in found] == [1, 3]
    assert found[1].suggested_strength == 0.9
    assert "little" in found[0].reason
    assert "before the first" in found[0].reason
    assert "e1" in found[1].reason


def test_no_candidate_when_nothing_is_stable_and_there_is_no_signal() -> None:
    rows = [
        row(0, cosine_final=0.1),
        row(1, cosine_final=0.5, movement=0.9, cosine_previous=0.2),
    ]
    assert pick_candidates(rows, []) == ()


def test_a_signal_at_the_first_epoch_gives_no_epoch_before_it() -> None:
    rows = [row(0, cosine_final=0.1), row(1, cosine_final=0.1, movement=0.9)]
    assert pick_candidates(rows, [signal(0)]) == ()


def test_the_epoch_before_the_signal_is_a_candidate_only_with_the_final_direction() -> None:
    rows = [
        row(0, cosine_final=0.4),
        row(1, cosine_final=0.5, movement=0.9),
        row(2, cosine_final=0.99, movement=0.9),
        row(3, cosine_final=1.0, movement=0.9),
    ]
    assert pick_candidates(rows, [signal(2)]) == ()


def test_the_first_epoch_is_never_the_epoch_before_the_signal() -> None:
    rows = [row(0, cosine_final=0.99), row(1, cosine_final=1.0, movement=0.9)]
    assert pick_candidates(rows, [signal(1)]) == ()


def test_the_final_epoch_at_a_strength_needs_a_known_previous_cosine() -> None:
    rows = [
        row(0, cosine_final=0.97),
        row(1, cosine_final=1.0, movement=0.05, cosine_previous=None),
    ]
    assert [c.position for c in pick_candidates(rows, [])] == [0]


@pytest.mark.parametrize(
    ("equivalent", "positions"),
    [(0.9499, [0, 1]), (0.95, [0]), (0.9884, [0]), (1.0, [0]), (1.05, [0])],
)
def test_the_final_epoch_at_a_strength_is_proposed_only_clearly_below_one(
    equivalent: float, positions: list[int]
) -> None:
    rows = [
        row(0, cosine_final=0.97, equivalent=equivalent),
        row(1, cosine_final=1.0, movement=0.05, equivalent=1.0),
    ]
    found = pick_candidates(rows, [])
    assert [c.position for c in found] == positions
    if len(positions) == 2:
        assert found[1].suggested_strength == equivalent
        assert f"at strength {equivalent:.2f}" in found[1].reason


def test_the_cosine_of_the_stable_candidate_is_written_with_three_decimals() -> None:
    rows = [
        row(0, cosine_final=0.9957),
        row(1, cosine_final=1.0, movement=0.05),
    ]
    reason = pick_candidates(rows, [])[0].reason
    assert "(cosine 0.996)" in reason
    assert "1.00" not in reason
