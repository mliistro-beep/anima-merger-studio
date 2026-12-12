"""The rank and rank rule numbers the Merge LoRA and Resize LoRA forms read the same way."""

import pytest

from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.viewmodel.bake_form import MAX_NUMBER_DIGITS
from anima_merger.viewmodel.rank_numbers import (
    InvalidRankValue,
    check_rank_method,
    number_text,
    parse_rank_param_text,
    parse_rank_text,
    rank_param_problem,
)

EMPTY = "A rank is needed here."


def test_a_rank_is_a_whole_number_from_one_to_the_most_a_lora_holds() -> None:
    assert parse_rank_text(" 32 ", EMPTY) == 32
    assert parse_rank_text("1", EMPTY) == 1
    assert parse_rank_text(str(MAX_LORA_RANK), EMPTY) == MAX_LORA_RANK


@pytest.mark.parametrize(
    "text",
    ["0", str(MAX_LORA_RANK + 1), "-4", "3.5", "1e2", "abc", "٣٢", "0" * MAX_NUMBER_DIGITS + "1"],
)
def test_a_rank_that_is_not_one_is_refused_with_the_range(text: str) -> None:
    with pytest.raises(InvalidRankValue) as caught:
        parse_rank_text(text, EMPTY)

    assert caught.value.field == "rank"
    assert f"1 to {MAX_LORA_RANK}" in str(caught.value) and EMPTY not in str(caught.value)


def test_a_huge_rank_is_refused_before_it_is_converted() -> None:
    with pytest.raises(InvalidRankValue):
        parse_rank_text("9" * 5000, EMPTY)  # int() would refuse a text this long


def test_an_empty_rank_says_what_the_caller_gave() -> None:
    with pytest.raises(InvalidRankValue) as caught:
        parse_rank_text("  ", EMPTY)

    assert str(caught.value) == EMPTY and caught.value.field == "rank"


def test_a_rank_rule_number_is_a_finite_number_written_with_a_point() -> None:
    assert parse_rank_param_text(" 0.95 ") == 0.95
    assert parse_rank_param_text("2") == 2.0
    assert parse_rank_param_text(".5") == 0.5
    assert parse_rank_param_text("1e-3") == 0.001


@pytest.mark.parametrize("text", ["0,95", "abc", "1e999", "nan", "inf", "1 2"])
def test_a_rank_rule_number_that_is_not_a_number_is_refused(text: str) -> None:
    with pytest.raises(InvalidRankValue) as caught:
        parse_rank_param_text(text)

    assert caught.value.field == "rank-param" and "written with a point" in str(caught.value)


def test_an_empty_rank_rule_number_is_asked_for() -> None:
    with pytest.raises(InvalidRankValue) as caught:
        parse_rank_param_text("")

    assert "needs a number" in str(caught.value) and "Advanced mode" in str(caught.value)


def test_the_length_of_a_rank_rule_number_can_be_bounded() -> None:
    assert parse_rank_param_text("0." + "9" * 40) > 0.99  # no bound by default
    with pytest.raises(InvalidRankValue) as caught:
        parse_rank_param_text("0." + "9" * 40, max_chars=12)

    assert "written with a point" in str(caught.value)
    assert parse_rank_param_text("0.95", max_chars=12) == 0.95


@pytest.mark.parametrize(
    ("method", "value", "wanted"),
    [
        ("sv_ratio", 1.0, "above 1"),
        ("sv_cumulative", 1.5, "above 0 and at most 1"),
        ("sv_fro", 0.0, "above 0 and at most 1"),
        ("sv_knee", -1.0, "above 0"),
    ],
)
def test_a_number_outside_the_range_of_its_method_is_said(
    method: str, value: float, wanted: str
) -> None:
    text = rank_param_problem(method, value)

    assert text is not None and wanted in text and method in text and "Advanced mode" in text


def test_a_number_inside_the_range_has_no_problem() -> None:
    assert rank_param_problem("sv_fro", 0.95) is None
    assert rank_param_problem("sv_knee", 1.0) is None


def test_a_rank_method_must_be_one_of_the_commands() -> None:
    check_rank_method("sv_fro")
    check_rank_method("fixed")
    with pytest.raises(InvalidRankValue) as caught:
        check_rank_method("sv_bogus")

    assert caught.value.field == "rank-method"
    assert "sv_bogus" in str(caught.value) and "sv_knee" in str(caught.value)


def test_a_number_is_written_as_typed_without_a_needless_point() -> None:
    assert number_text(2.0) == "2" and number_text(0.95) == "0.95" and number_text(1e-3) == "0.001"
