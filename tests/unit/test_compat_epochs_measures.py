"""The numbers of the epoch comparison, against dense full-matrix computations."""

import math
from pathlib import Path

import pytest

from anima_merger.core.compat_epochs_types import ADVICE, CANDIDATES_NOTE
from anima_merger.core.compat_errors import InvalidEpochsRequest
from anima_merger.core.safety_types import Code
from tests.unit.compat_helpers import dense_for, in_block, random_fn
from tests.unit.epochs_helpers import (
    coefficient_epochs,
    compare,
    dense_epochs,
    dot,
    entries_of,
    norm,
    scaled,
    write_epochs,
)
from tests.unit.lora_analysis_helpers import random_factors, write_factors

COEFFICIENTS = [1.0, 1.1, 1.3, 1.6]


def test_epochs_with_growing_norm_are_ordered_and_measured(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, COEFFICIENTS)
    shuffled = [paths[2], paths[0], paths[3], paths[1]]
    report = compare(entries_of(shuffled))
    assert report.criterion == "ss_epoch"
    assert [r.epoch for r in report.epochs] == [1, 2, 3, 4]
    assert [r.position for r in report.epochs] == [0, 1, 2, 3]
    assert [r.name for r in report.epochs] == [p.name for p in paths]
    unit = norm(dense_for(paths[0], 1.0))
    final = COEFFICIENTS[-1]
    for row, c in zip(report.epochs, COEFFICIENTS, strict=True):
        assert row.norm == pytest.approx(c * unit, rel=1e-5)
        assert row.cosine_final == pytest.approx(1.0, abs=1e-6)
        assert row.strength_equivalent_final == pytest.approx(c / final, rel=1e-5)
    first = report.epochs[0]
    assert (first.growth, first.growth_unit, first.movement, first.cosine_previous) == (
        None,
        None,
        None,
        None,
    )
    for k in (1, 2, 3):
        row, change = report.epochs[k], COEFFICIENTS[k] / COEFFICIENTS[k - 1] - 1
        assert row.movement == pytest.approx(change, abs=1e-5)
        assert row.growth == pytest.approx(change, abs=1e-5)
        assert row.growth_unit == "per_epoch"
        assert row.cosine_previous == pytest.approx(1.0, abs=1e-6)
    assert report.advice == ADVICE
    assert report.candidates_note == CANDIDATES_NOTE
    assert "same direction" in ADVICE
    assert report.target_blocks == 28


def test_growth_is_per_1000_steps_when_the_steps_are_known(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 1.2], steps=[1000, 3000])
    row = compare(entries_of(paths)).epochs[1]
    assert row.growth_unit == "per_1000_steps"
    assert row.growth == pytest.approx(0.2 / 2000 * 1000, abs=1e-5)


def test_growth_is_per_epoch_when_the_steps_do_not_rise(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 1.2], steps=[500, 500])
    row = compare(entries_of(paths)).epochs[1]
    assert row.growth_unit == "per_epoch"
    assert row.growth == pytest.approx(0.2, abs=1e-5)


def test_the_unit_is_never_mixed_in_one_report(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 1.1, 1.2], steps=[100, 200, None])
    rows = compare(entries_of(paths)).epochs
    assert [r.growth_unit for r in rows] == [None, "per_epoch", "per_epoch"]
    assert rows[1].growth == pytest.approx(0.1, abs=1e-5)
    assert rows[2].growth == pytest.approx(1.2 / 1.1 - 1, abs=1e-5)


def test_the_unit_is_per_1000_steps_for_every_row_when_all_steps_rise(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 1.1, 1.2], steps=[100, 200, 400])
    rows = compare(entries_of(paths)).epochs
    assert [r.growth_unit for r in rows] == [None, "per_1000_steps", "per_1000_steps"]
    assert rows[2].growth == pytest.approx((1.2 / 1.1 - 1) / 200 * 1000, abs=1e-4)


def test_steps_that_fall_with_the_epoch_warn_and_the_growth_is_per_epoch(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 1.1, 1.2], steps=[1000, 3000, 2000])
    report = compare(entries_of(paths))
    (finding,) = [f for f in report.findings if f.code is Code.EPOCHS_STEPS_NOT_RISING]
    assert f"{paths[1].name!r} is epoch 2 at 3000 steps" in finding.message
    assert f"{paths[2].name!r} is epoch 3 at 2000 steps" in finding.message
    assert [r.growth_unit for r in report.epochs] == [None, "per_epoch", "per_epoch"]


def test_an_epoch_that_is_twice_the_previous_has_equivalence_one_half(tmp_path: Path) -> None:
    report = compare(entries_of(coefficient_epochs(tmp_path, [1.0, 2.0])))
    assert report.epochs[0].strength_equivalent_final == pytest.approx(0.5, rel=1e-5)
    assert report.epochs[1].movement == pytest.approx(1.0, abs=1e-5)


def test_identical_epochs_do_not_move_and_have_no_signal(tmp_path: Path) -> None:
    report = compare(entries_of(coefficient_epochs(tmp_path, [1.0, 1.0, 1.0])))
    for row in report.epochs[1:]:
        assert row.movement == pytest.approx(0.0, abs=1e-6)
        assert row.cosine_previous == pytest.approx(1.0, abs=1e-6)
        assert row.growth == pytest.approx(0.0, abs=1e-6)
    for row in report.epochs:
        assert row.cosine_final == pytest.approx(1.0, abs=1e-6)
        assert row.strength_equivalent_final == pytest.approx(1.0, rel=1e-6)
    assert report.signals == ()
    assert report.top_growing == ()
    assert report.candidates[0].position == 0
    assert report.findings == ()
    assert report.problems == ()


def test_two_epochs_are_the_minimum_and_are_compared(tmp_path: Path) -> None:
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(2)])
    report = compare(entries_of(paths))
    assert [r.position for r in report.epochs] == [0, 1]
    assert report.epochs[1].cosine_final == pytest.approx(1.0, abs=1e-6)
    assert abs(report.epochs[0].cosine_final or 1.0) < 0.01
    assert report.modules_measured == 280


def test_thirty_epochs_are_accepted_and_thirty_one_are_refused(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0 + 0.01 * k for k in range(30)])
    report = compare(entries_of(paths))
    assert [r.position for r in report.epochs] == list(range(30))
    assert report.epochs[29].norm == pytest.approx(1.29 * report.epochs[0].norm, rel=1e-5)
    with pytest.raises(InvalidEpochsRequest, match=r"31 epochs.*at most 30"):
        compare(entries_of([*paths, paths[0]]))


def test_a_final_epoch_with_no_update_gives_no_cosines_and_no_division(tmp_path: Path) -> None:
    report = compare(entries_of(coefficient_epochs(tmp_path, [1.0, 0.0])))
    first, last = report.epochs
    assert (first.cosine_final, first.strength_equivalent_final) == (None, None)
    assert (last.norm, last.cosine_final, last.cosine_previous) == (0.0, None, None)
    assert last.growth == pytest.approx(-1.0, abs=1e-6)
    assert last.movement == pytest.approx(1.0, abs=1e-6)
    assert report.signals == ()
    assert report.candidates == ()


def test_unrelated_epochs_match_the_dense_numbers_with_different_ranks(tmp_path: Path) -> None:
    fns = [random_fn(1, rank=2), random_fn(2, rank=3), random_fn(3, rank=2)]
    paths = write_epochs(tmp_path, fns)
    report = compare(entries_of(paths))
    dense = dense_epochs(paths)
    for k, row in enumerate(report.epochs):
        assert row.norm == pytest.approx(norm(dense[k]), rel=1e-5)
        assert row.cosine_final == pytest.approx(
            dot(dense[k], dense[2]) / (norm(dense[k]) * norm(dense[2])), abs=1e-5
        )
        if k == 2:
            assert row.strength_equivalent_final == pytest.approx(1.0, rel=1e-5)
        else:
            assert row.strength_equivalent_final is None
        if k:
            diff = {m: dense[k][m] - dense[k - 1][m] for m in dense[k]}
            assert row.movement == pytest.approx(norm(diff) / norm(dense[k - 1]), rel=1e-4)
            assert row.cosine_previous == pytest.approx(
                dot(dense[k], dense[k - 1]) / (norm(dense[k]) * norm(dense[k - 1])), abs=1e-5
            )


def test_the_equivalence_is_only_given_when_the_direction_is_the_final_one(tmp_path: Path) -> None:
    paths = write_epochs(tmp_path, [random_fn(1), random_fn(2)])
    report = compare(entries_of(paths))
    assert abs(report.epochs[0].cosine_final or 0.0) < 0.95
    assert report.epochs[0].strength_equivalent_final is None
    assert report.epochs[1].strength_equivalent_final == pytest.approx(1.0, rel=1e-6)


def test_block_rows_hold_the_norm_and_the_share_of_every_epoch(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 2.0])
    report = compare(entries_of(paths))
    dense = dense_epochs(paths)
    assert [row.block for row in report.blocks] == list(range(28))
    for row in report.blocks:
        for k in (0, 1):
            assert row.norms[k] == pytest.approx(norm(dense[k], in_block(row.block)), rel=1e-5)
            share = norm(dense[k], in_block(row.block)) ** 2 / norm(dense[k]) ** 2
            assert row.shares[k] == pytest.approx(share, rel=1e-5)
    for k in (0, 1):
        assert sum(row.shares[k] for row in report.blocks) == pytest.approx(1.0, rel=1e-6)


def test_components_hold_the_norm_per_epoch(tmp_path: Path) -> None:
    paths = coefficient_epochs(tmp_path, [1.0, 2.0])
    report = compare(entries_of(paths))
    assert [c.component for c in report.components] == ["self_attn", "cross_attn", "mlp", "adaln"]
    dense = dense_epochs(paths)
    mlp = next(c for c in report.components if c.component == "mlp")
    want = norm(dense[0], lambda p: p.startswith("blocks.") and ".mlp." in p)
    assert mlp.norms[0] == pytest.approx(want, rel=1e-5)
    assert mlp.norms[1] == pytest.approx(2 * want, rel=1e-5)


def test_the_blocks_that_grow_most_are_listed_with_their_ratio(tmp_path: Path) -> None:
    base = random_fn(1)
    fns = [
        base,
        scaled(base, 3.0, lambda p: p.startswith("blocks.5.")),
        scaled(
            scaled(base, 5.0, lambda p: p.startswith("blocks.5.")),
            2.0,
            lambda p: p.startswith("blocks.9."),
        ),
    ]
    report = compare(entries_of(write_epochs(tmp_path, fns)))
    assert [g.block for g in report.top_growing] == [5, 9]
    assert report.top_growing[0].ratio == pytest.approx(5.0, rel=1e-5)
    assert report.top_growing[1].ratio == pytest.approx(2.0, rel=1e-5)
    assert report.top_growing[0].last_norm == pytest.approx(
        5 * report.top_growing[0].first_norm, rel=1e-5
    )


def test_the_text_encoder_norm_is_apart_from_the_dit_norm(tmp_path: Path) -> None:
    from tests.unit.compat_helpers import factors_lora

    paths = [
        factors_lora(
            tmp_path,
            f"t{k}.safetensors",
            scaled(random_fn(1), c),
            text_encoder=True,
            metadata={"ss_epoch": str(k + 1)},
        )
        for k, c in enumerate([1.0, 2.0])
    ]
    row = compare(entries_of(paths)).epochs
    assert row[0].text_encoder_norm > 0
    assert row[1].text_encoder_norm == pytest.approx(2 * row[0].text_encoder_norm, rel=1e-5)
    assert row[1].norm == pytest.approx(2 * row[0].norm, rel=1e-5)
    assert math.isfinite(row[0].norm)


def test_an_epoch_with_no_update_gives_no_ratio_instead_of_dividing_by_zero(tmp_path: Path) -> None:
    report = compare(entries_of(coefficient_epochs(tmp_path, [0.0, 1.0, 2.0])))
    empty, second, third = report.epochs
    assert (empty.norm, empty.cosine_final) == (0.0, None)
    assert (second.growth, second.growth_unit, second.movement, second.cosine_previous) == (
        None,
        None,
        None,
        None,
    )
    assert third.movement == pytest.approx(1.0, abs=1e-5)
    assert report.top_growing == ()


def test_modules_outside_the_main_blocks_have_their_own_component_row(tmp_path: Path) -> None:
    paths = []
    for epoch, factor in ((1, 1.0), (2, 2.0)):
        modules = {}
        for index, module in enumerate(
            ("blocks.3.self_attn.q_proj", "llm_adapter.blocks.0.self_attn.q_proj")
        ):
            down, up = random_factors(module, 2, 10 + index)
            modules[module] = (down, up * factor, None)
        paths.append(
            write_factors(
                tmp_path / f"e{epoch}.safetensors", modules, metadata={"ss_epoch": str(epoch)}
            )
        )
    report = compare(entries_of(paths))
    assert report.components[-1].component == "llm_adapter"
    assert report.components[-1].norms[1] == pytest.approx(
        2 * report.components[-1].norms[0], rel=1e-5
    )
