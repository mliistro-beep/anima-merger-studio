"""The rank rules: which rank each method picks on known singular values, and their validation.

The expected ranks are worked out by hand from the formulas of the references (sd-scripts
`networks/resize_lora.py`: index_sv_cumulative, index_sv_fro, index_sv_ratio, rank_resize;
ComfyUI-KJNodes `nodes/lora_nodes.py`: index_sv_knee).
"""

import math
from typing import Any

import pytest

from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.lora_merge_errors import InvalidLoraMergeRequest
from anima_merger.core.lora_rank_rules import RankMethod, RankRule, choose_rank

BIG = MAX_LORA_RANK


def rule(method: str, param: float | None = None, max_rank: int = BIG) -> RankRule:
    return RankRule(RankMethod(method), param, max_rank)


# S = [8, 4, 2, 1, 1]: sum 16, cumulative shares .5 .75 .875 .9375 1; squares 64 16 4 1 1 (sum 86),
# cumulative shares of the squares 64/86 80/86 84/86 85/86 1.
DECAY = [8.0, 4.0, 2.0, 1.0, 1.0]


@pytest.mark.parametrize(
    ("param", "want"),
    [(0.5, 1), (0.51, 2), (0.75, 2), (0.76, 3), (0.9, 4), (0.9375, 4), (0.94, 5), (1.0, 5)],
)
def test_sv_cumulative_takes_the_first_value_whose_share_reaches_the_target(
    param: float, want: int
) -> None:
    assert choose_rank(rule("sv_cumulative", param), DECAY, 5) == want


@pytest.mark.parametrize(
    ("param", "want"), [(0.5, 1), (0.8, 1), (0.9, 2), (0.97, 3), (0.99, 4), (1.0, 5)]
)
def test_sv_fro_compares_the_share_of_the_squares_with_the_square_of_the_param(
    param: float, want: int
) -> None:
    # 0.8 -> target 0.64 <= 64/86; 0.9 -> 0.81 needs 80/86; 0.97 -> 0.9409 needs 84/86;
    # 0.99 -> 0.9801 needs 85/86
    assert choose_rank(rule("sv_fro", param), DECAY, 5) == want


@pytest.mark.parametrize(
    ("param", "want"),
    [(1.5, 1), (2.0, 1), (2.01, 2), (4.0, 2), (4.01, 3), (8.0, 3), (16.0, 5), (1000.0, 5)],
)
def test_sv_ratio_counts_the_values_strictly_above_the_first_over_the_param(
    param: float, want: int
) -> None:
    # 2 -> keep S > 4: only 8; 4 -> S > 2: 8, 4; 8 -> S > 1: 8, 4, 2 (1 is not above 1)
    assert choose_rank(rule("sv_ratio", param), DECAY, 5) == want


def test_a_target_exactly_at_a_share_stops_at_that_value() -> None:
    equal = [1.0, 1.0, 1.0, 1.0]
    assert choose_rank(rule("sv_cumulative", 0.25), equal, 4) == 1
    assert choose_rank(rule("sv_cumulative", 0.5), equal, 4) == 2
    assert choose_rank(rule("sv_fro", 0.5), equal, 4) == 1  # 0.5 ** 2 = 0.25
    assert choose_rank(rule("sv_fro", 1.0), equal, 4) == 4


def test_trailing_zeros_are_not_needed_to_reach_a_full_share() -> None:
    assert choose_rank(rule("sv_fro", 1.0), [3.0, 1.0, 0.0, 0.0], 4) == 2
    assert choose_rank(rule("sv_cumulative", 1.0), [3.0, 1.0, 0.0, 0.0], 4) == 2


def test_equal_values_with_a_ratio_keep_them_all() -> None:
    assert choose_rank(rule("sv_ratio", 2.0), [1.0, 1.0, 1.0, 1.0], 4) == 4


@pytest.mark.parametrize(
    ("method", "param"),
    [("sv_ratio", 2.0), ("sv_cumulative", 0.9), ("sv_fro", 0.9), ("sv_knee", 1.0)],
)
def test_a_single_value_gives_rank_one(method: str, param: float) -> None:
    assert choose_rank(rule(method, param), [5.0], 1) == 1


@pytest.mark.parametrize(
    ("method", "param"),
    [("sv_ratio", 2.0), ("sv_cumulative", 0.9), ("sv_fro", 0.9), ("sv_knee", 1.0)],
)
@pytest.mark.parametrize("values", [[0.0, 0.0, 0.0], [1e-6, 1e-7], [5e-7]])
def test_a_module_with_no_update_gets_rank_one(
    method: str, param: float, values: list[float]
) -> None:
    # the references say so too: the largest value at or under 1e-6 sets the dim to 1
    assert choose_rank(rule(method, param), values, len(values)) == 1


def test_a_largest_value_just_above_the_zero_limit_is_a_real_update() -> None:
    assert choose_rank(rule("sv_ratio", 2.0), [2e-6, 1.9e-6, 1e-9], 3) == 2


def test_the_fixed_rule_ignores_the_values_and_even_zeros() -> None:
    assert choose_rank(rule("fixed", None, 4), DECAY, 5) == 4
    assert choose_rank(rule("fixed", None, 4), [0.0] * 5, 5) == 4


@pytest.mark.parametrize("method", ["fixed", "sv_ratio", "sv_cumulative", "sv_fro", "sv_knee"])
def test_the_rank_is_capped_by_max_rank_the_values_and_the_module(method: str) -> None:
    param = {"fixed": None, "sv_ratio": 1000.0, "sv_cumulative": 1.0, "sv_fro": 1.0}.get(
        method, 100.0
    )
    many = [1.0] * 10
    assert choose_rank(rule(method, param, 3), many, 10) == 3
    assert choose_rank(rule(method, param, 8), many, 6) == 6  # the module cannot hold more
    assert choose_rank(rule(method, param, 8), [1.0] * 4, 10) <= 4  # nor can the values


def test_the_fixed_rank_is_capped_by_the_module_and_the_values() -> None:
    assert choose_rank(rule("fixed", None, 100), [1.0] * 10, 6) == 6
    assert choose_rank(rule("fixed", None, 100), [1.0] * 4, 10) == 4


def reference_knee(values: list[float]) -> int:
    """Kneedle on the cumulative energy, written apart from the code under test: the k that
    maximizes E_k - k / n, the first one on ties."""
    total = sum(v * v for v in values)
    best, found, running = -1.0, 1, 0.0
    for k, value in enumerate(values, start=1):
        running += value * value
        distance = running / total - k / len(values)
        if distance > best:
            best, found = distance, k
    return found


EXPONENTIAL = [math.exp(-i / 8) for i in range(64)]
HARMONIC = [1 / (1 + i) for i in range(64)]
FLAT_THEN_DROP = [1.0] * 16 + [0.05] * 48
FIVE_STRONG = [10.0, 9.0, 8.0, 7.0, 6.0] + [0.3 - 0.002 * i for i in range(59)]


@pytest.mark.parametrize(
    ("values", "want"),
    [(FLAT_THEN_DROP, 16), (EXPONENTIAL, 11), (HARMONIC, 6), (FIVE_STRONG, 5)],
)
def test_the_knee_of_the_cumulative_energy_gives_sensible_ranks(
    values: list[float], want: int
) -> None:
    assert reference_knee(values) == want  # worked out apart from choose_rank
    assert choose_rank(rule("sv_knee", 1.0), values, 64) == want


def test_the_multiplier_scales_the_knee_and_rounds_halves_up() -> None:
    assert choose_rank(rule("sv_knee", 0.5), EXPONENTIAL, 64) == 6  # 5.5
    assert choose_rank(rule("sv_knee", 2.0), EXPONENTIAL, 64) == 22
    assert choose_rank(rule("sv_knee", 0.5), FIVE_STRONG, 64) == 3  # 2.5, not banker's rounding
    assert choose_rank(rule("sv_knee", 0.01), EXPONENTIAL, 64) == 1  # never under 1


def test_a_larger_multiplier_never_gives_fewer() -> None:
    ranks = [choose_rank(rule("sv_knee", m), HARMONIC, 64) for m in (0.2, 0.5, 1.0, 1.5, 3.0)]
    assert ranks == sorted(ranks)


def test_the_knee_is_capped_by_max_rank_the_values_and_the_module() -> None:
    assert choose_rank(rule("sv_knee", 1.0, 8), EXPONENTIAL, 64) == 8
    assert choose_rank(rule("sv_knee", 4.0), EXPONENTIAL, 64) == 44
    assert choose_rank(rule("sv_knee", 100.0), EXPONENTIAL, 64) == 64  # the number of values
    assert choose_rank(rule("sv_knee", 1.0), EXPONENTIAL, 9) == 9  # the module


def test_on_equal_distances_the_first_value_wins() -> None:
    # equal values: E_k = k / n, so every distance is 0
    assert choose_rank(rule("sv_knee", 1.0), [1.0] * 4, 4) == 1


def test_the_knee_of_one_value_is_one_and_of_two_values_is_found() -> None:
    assert choose_rank(rule("sv_knee", 1.0), [3.0], 1) == 1
    # [3, 1]: E = 0.9, 1; distances 0.9 - 0.5 and 1 - 1
    assert choose_rank(rule("sv_knee", 1.0), [3.0, 1.0], 2) == 1


def test_the_result_is_a_python_int() -> None:
    assert type(choose_rank(rule("sv_fro", 0.9), DECAY, 5)) is int


# validation ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "param", "bad"),
    [
        ("sv_ratio", 1.0, "above 1"),
        ("sv_ratio", 0.5, "above 1"),
        ("sv_cumulative", 0.0, "above 0 and at most 1"),
        ("sv_cumulative", 1.01, "above 0 and at most 1"),
        ("sv_fro", 0.0, "above 0 and at most 1"),
        ("sv_fro", -0.5, "above 0 and at most 1"),
        ("sv_knee", 0.0, "above 0"),
        ("sv_knee", -1.0, "above 0"),
    ],
)
def test_a_parameter_out_of_range_is_refused_with_advice(
    method: str, param: float, bad: str
) -> None:
    with pytest.raises(InvalidLoraMergeRequest, match=bad):
        rule(method, param)


@pytest.mark.parametrize("method", ["sv_ratio", "sv_cumulative", "sv_fro", "sv_knee"])
@pytest.mark.parametrize("param", [None, math.nan, math.inf, True, "0.9"])
def test_a_dynamic_rule_needs_a_finite_number(method: str, param: Any) -> None:
    with pytest.raises(InvalidLoraMergeRequest, match="needs a parameter|finite number"):
        rule(method, param)


def test_the_boundaries_are_accepted() -> None:
    assert rule("sv_cumulative", 1.0).param == 1.0
    assert rule("sv_fro", 1e-9).param == 1e-9
    assert rule("sv_ratio", 1.0001).param == 1.0001
    assert rule("sv_knee", 1e-9).param == 1e-9


def test_the_fixed_rule_takes_no_parameter() -> None:
    with pytest.raises(InvalidLoraMergeRequest, match="fixed rank takes no parameter"):
        rule("fixed", 0.9)
    assert rule("fixed", None, 16).param is None


@pytest.mark.parametrize("max_rank", [0, -1, BIG + 1, True, 4.0, None, "8"])
def test_max_rank_is_a_whole_number_in_range(max_rank: Any) -> None:
    with pytest.raises(InvalidLoraMergeRequest, match="rank"):
        rule("fixed", None, max_rank)


def test_the_largest_and_smallest_ranks_are_accepted() -> None:
    assert rule("fixed", None, 1).max_rank == 1
    assert rule("fixed", None, BIG).max_rank == BIG


def test_an_unknown_method_is_refused_and_the_text_of_a_method_is_accepted() -> None:
    with pytest.raises(InvalidLoraMergeRequest, match="sv_fro"):
        RankRule("sv_median", 0.9, 8)  # type: ignore[arg-type]
    assert RankRule("sv_fro", 0.9, 8).method is RankMethod.SV_FRO  # type: ignore[arg-type]


def test_an_integer_parameter_is_stored_as_a_float() -> None:
    assert rule("sv_ratio", 2).param == 2.0 and isinstance(rule("sv_ratio", 2).param, float)


def test_the_rule_is_immutable_and_describes_itself() -> None:
    fixed, dynamic = rule("fixed", None, 16), rule("sv_fro", 0.95, 32)
    with pytest.raises(AttributeError):
        fixed.max_rank = 4  # type: ignore[misc]
    assert fixed.describe() == "fixed rank 16"
    assert dynamic.describe() == "sv_fro 0.95, at most 32 per module"
    assert not fixed.is_dynamic and dynamic.is_dynamic


def test_a_method_that_is_not_text_is_refused() -> None:
    with pytest.raises(InvalidLoraMergeRequest, match="not known"):
        RankRule(5, None, 8)  # type: ignore[arg-type]


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_an_integer_beyond_float_range_is_a_typed_error_not_an_overflow(huge: int) -> None:
    with pytest.raises(InvalidLoraMergeRequest, match="finite number"):
        rule("sv_fro", huge)


def test_a_fixed_rank_on_a_module_with_no_update_keeps_the_rank_asked() -> None:
    # documented behaviour: a fixed rank looks at no value (a dynamic rule gives rank 1)
    assert choose_rank(rule("fixed", None, 6), [0.0] * 8, 8) == 6
    assert choose_rank(rule("sv_fro", 0.9, 6), [0.0] * 8, 8) == 1
    assert "no value" in (choose_rank.__doc__ or "") + (RankRule.__doc__ or "")
