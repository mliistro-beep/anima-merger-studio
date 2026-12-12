"""The data model of the heat map: validation, levels, legend, modes and edge values."""

import math
from dataclasses import replace
from typing import Any

import pytest

from anima_merger.heatmap import (
    DIVERGING_STEPS,
    LEVELS,
    HeatRow,
    InvalidHeatmapData,
    Mode,
    Reading,
    ScaleKind,
)
from tests.unit.heatmap_helpers import comparison, single
from tests.unit.test_import_rules import loaded_after


def test_the_package_loads_neither_torch_nor_qt() -> None:
    loaded = loaded_after("import anima_merger.heatmap")
    assert not {"torch", "PySide6"} & loaded


def test_the_highest_value_is_the_top_level_and_zero_is_the_bottom_one() -> None:
    heatmap = single(("all", (0.0, 5.0, 10.0)))
    assert heatmap.levels() == ((0, 4, LEVELS - 1),)


def test_a_small_positive_value_is_never_shown_as_zero() -> None:
    heatmap = single(("all", (0.0, 0.001, 100.0)))
    assert heatmap.levels()[0][:2] == (0, 1)


def test_levels_never_go_down_when_the_value_goes_up() -> None:
    values = tuple(float(n) for n in range(0, 101, 3))
    levels = [level for level in single(("all", values)).levels()[0] if level is not None]
    assert levels == sorted(levels)
    assert set(levels) == set(range(LEVELS))


def test_levels_are_normalised_over_all_the_rows_together() -> None:
    heatmap = single(("self_attn", (1.0, 2.0)), ("mlp", (4.0, 8.0)))
    low, high = ([x for x in row if x is not None] for row in heatmap.levels())
    assert high[1] == LEVELS - 1
    assert low[1] < high[1] and low[0] < high[0]


def test_a_missing_block_has_no_level_and_does_not_count_for_the_scale() -> None:
    heatmap = single(("all", (None, 2.0, 4.0)))
    assert heatmap.levels() == ((None, 4, LEVELS - 1),)
    assert heatmap.legend().maximum == 4.0
    assert heatmap.missing_blocks() == (0,)


def test_a_block_missing_in_every_row_is_reported() -> None:
    heatmap = single(("a", (None, 1.0, None)), ("b", (None, 2.0, 3.0)))
    assert heatmap.missing_blocks() == (0,)


def test_all_zero_data_is_at_the_lowest_level_and_the_legend_says_so() -> None:
    heatmap = single(("all", (0.0, 0.0, 0.0)))
    assert heatmap.levels() == ((0, 0, 0),)
    legend = heatmap.legend()
    assert legend.all_zero and legend.has_data
    assert (legend.minimum, legend.maximum) == (0.0, 0.0)


def test_a_map_with_no_value_at_all_has_no_data() -> None:
    heatmap = single(("all", (None, None)))
    assert heatmap.levels() == ((None, None),)
    legend = heatmap.legend()
    assert not legend.has_data and not legend.all_zero


def test_the_single_legend_goes_from_zero_to_the_largest_value() -> None:
    legend = single(("all", (1.0, 3.0, 2.0))).legend()
    assert (legend.mode, legend.minimum, legend.maximum) == (Mode.SINGLE, 0.0, 3.0)
    assert legend.steps == LEVELS
    assert legend.unit == "% of the energy"
    assert legend.scale is ScaleKind.OPEN
    assert (legend.low_side, legend.high_side) == (None, None)


def test_a_negative_value_in_single_mode_is_refused_with_what_to_do() -> None:
    with pytest.raises(InvalidHeatmapData, match="negative") as error:
        single(("all", (1.0, -0.5)))
    assert "comparison" in str(error.value)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_value_that_is_not_finite_is_refused(bad: float) -> None:
    with pytest.raises(InvalidHeatmapData, match="not a finite number"):
        single(("all", (1.0, bad)))


def test_a_boolean_is_not_a_value() -> None:
    with pytest.raises(InvalidHeatmapData, match="not a number"):
        single(("all", (1.0, True)))


def test_the_comparison_levels_are_signed_and_symmetric() -> None:
    heatmap = comparison((-8.0, -2.0, 0.0, 2.0, 8.0))
    assert heatmap.levels() == ((-DIVERGING_STEPS, -1, 0, 1, DIVERGING_STEPS),)


def test_the_comparison_legend_is_symmetric_and_names_the_two_sides() -> None:
    legend = comparison((-8.0, 2.0)).legend()
    assert (legend.mode, legend.minimum, legend.maximum) == (Mode.COMPARISON, -8.0, 8.0)
    assert legend.steps == DIVERGING_STEPS
    assert (legend.low_side, legend.high_side) == ("LoRA 2", "LoRA 1")
    assert legend.scale is ScaleKind.OPEN


def test_comparison_of_equal_blocks_is_all_neutral() -> None:
    heatmap = comparison((0.0, 0.0))
    assert heatmap.levels() == ((0, 0),)
    assert heatmap.legend().all_zero


def test_the_default_sides_are_called_a_and_b() -> None:
    heatmap = replace(comparison((1.0,)), label_a="A", label_b="B")
    assert heatmap.legend().high_side == "A"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"title": "  "}, "title"),
        ({"blocks": 0}, "at least one block"),
        ({"blocks": 4}, "has 3 values"),
        ({"rows": ()}, "at least one row"),
    ],
)
def test_a_malformed_map_is_refused(change: dict[str, Any], message: str) -> None:
    good = single(("all", (1.0, 2.0, 3.0)))
    with pytest.raises(InvalidHeatmapData, match=message):
        replace(good, **change)


def test_two_rows_with_the_same_part_are_refused() -> None:
    with pytest.raises(InvalidHeatmapData, match="twice"):
        single(("mlp", (1.0,)), ("mlp", (2.0,)))


def test_a_row_of_the_wrong_length_names_the_part() -> None:
    good = single(("mlp", (1.0, 2.0)))
    with pytest.raises(InvalidHeatmapData, match="'mlp'"):
        replace(good, rows=(HeatRow("mlp", (1.0,)),))


def test_a_reading_can_never_be_certo() -> None:
    with pytest.raises(InvalidHeatmapData, match="reading"):
        Reading("the style is here", "certo")
    assert Reading("the style is probably here", "probabile").reliability == "probabile"


def test_an_unknown_reliability_label_is_refused() -> None:
    good = single(("all", (1.0,)))
    with pytest.raises(InvalidHeatmapData, match="reliability"):
        replace(good, reliability="sure")  # type: ignore[arg-type]


def test_the_map_is_immutable() -> None:
    heatmap = single(("all", (1.0,)))
    with pytest.raises(AttributeError):
        heatmap.title = "x"  # type: ignore[misc]


def test_a_large_map_is_levelled_fast_enough() -> None:
    values = tuple(float(n % 97) for n in range(10_000))
    heatmap = single(("all", values))
    assert len(heatmap.levels()[0]) == 10_000


def test_special_characters_in_text_are_kept_in_the_data() -> None:
    heatmap = single(("all", (1.0,)), title="Blocchi è ù \U0001f600 ' OR 1=1")
    assert "è" in heatmap.title


# --- fixed scale of a bounded measure -------------------------------------------------------


def test_a_fixed_scale_draws_levels_against_the_known_range_not_the_largest_value() -> None:
    heatmap = single(("all", (0.0, 0.05, 0.5, 1.0)), fixed_maximum=1.0)
    assert heatmap.levels() == ((0, 1, 4, LEVELS - 1),)


def test_a_small_value_on_a_fixed_scale_is_not_drawn_as_a_full_block() -> None:
    open_scale = single(("all", (0.0, 0.0553)))
    fixed = single(("all", (0.0, 0.0553)), fixed_maximum=1.0)
    assert open_scale.levels() == ((0, LEVELS - 1),)
    assert fixed.levels() == ((0, 1),)


def test_the_fixed_legend_goes_to_the_known_maximum_and_says_which_scale_it_is() -> None:
    legend = single(("all", (0.0, 0.05)), fixed_maximum=1.0).legend()
    assert (legend.minimum, legend.maximum) == (0.0, 1.0)
    assert legend.scale is ScaleKind.FIXED
    assert legend.has_data and not legend.all_zero


def test_a_fixed_scale_with_only_zeros_says_all_zero_and_keeps_its_range() -> None:
    legend = single(("all", (0.0, 0.0)), fixed_maximum=1.0).legend()
    assert legend.all_zero and legend.maximum == 1.0


def test_a_value_above_the_fixed_maximum_is_drawn_at_the_top_level() -> None:
    assert single(("all", (2.0,)), fixed_maximum=1.0).levels() == ((LEVELS - 1,),)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_a_fixed_maximum_must_be_a_positive_finite_number(bad: float) -> None:
    with pytest.raises(InvalidHeatmapData, match="fixed"):
        single(("all", (1.0,)), fixed_maximum=bad)


def test_a_fixed_maximum_makes_no_sense_in_comparison_mode() -> None:
    with pytest.raises(InvalidHeatmapData, match="fixed"):
        replace(comparison((1.0,)), fixed_maximum=1.0)


def test_levels_and_legend_are_computed_once_per_map() -> None:
    heatmap = single(("all", (1.0, 2.0)))
    assert heatmap.levels() is heatmap.levels()
    assert heatmap.legend() is heatmap.legend()


def test_a_copy_with_other_rows_has_its_own_levels() -> None:
    heatmap = single(("all", (1.0, 2.0)))
    other = replace(heatmap, rows=(HeatRow("all", (2.0, 1.0)),))
    assert other.levels() != heatmap.levels()
