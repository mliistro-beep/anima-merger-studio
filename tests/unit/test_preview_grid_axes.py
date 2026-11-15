"""The axes of `grid`: the text of an axis, the rules that need no file, the number of cells."""

import pytest

from anima_merger.preview.grid_axes import (
    MAX_CELLS,
    Axis,
    AxisError,
    AxisFacts,
    cell_count,
    check_axes,
    parse_axis,
)

FACTS = AxisFacts(prompt="a cat on a red sofa", lora_count=2, merging=False, weight_options=())


def axes(*specs: str) -> tuple[Axis, ...]:
    return tuple(parse_axis(flag, spec) for flag, spec in zip("xyz", specs, strict=False))


def rejected(*specs: str, facts: AxisFacts = FACTS) -> str:
    with pytest.raises(AxisError) as caught:
        check_axes(axes(*specs), facts)
    return str(caught.value)


def test_an_axis_is_a_name_and_its_values_in_the_order_given() -> None:
    axis = parse_axis("y", "seed=3,1,2")

    assert axis == Axis("y", "seed", ("3", "1", "2"))


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("seed", "NAME=VALUE1,VALUE2"),
        ("seed=", "no values"),
        ("=1,2", "no name"),
        ("colour=1,2", "unknown axis"),
        ("seed=1,,2", "empty value"),
        ("seed=1,2,1", "twice"),
        ("strength0=1", "strengthN"),
        ("strengthx=1", "strengthN"),
    ],
)
def test_a_badly_written_axis_says_how_to_write_it(text: str, fragment: str) -> None:
    with pytest.raises(AxisError, match=fragment):
        parse_axis("x", text)


@pytest.mark.parametrize(
    ("text", "fragment"),
    [("seed=1,a", "whole number"), ("steps=2.5", "whole number"), ("cfg=high", "number")],
)
def test_a_value_of_the_wrong_kind_is_refused_naming_it(text: str, fragment: str) -> None:
    assert fragment in rejected(text)


def test_the_same_name_on_two_axes_is_refused() -> None:
    assert "seed" in rejected("seed=1,2", "seed=3,4") and "twice" in rejected(
        "seed=1,2", "seed=3,4"
    )


def test_two_strength_axes_of_different_loras_are_two_names() -> None:
    check_axes(axes("strength1=0.5,1", "strength2=0.5,1"), FACTS)


def test_a_strength_axis_must_name_a_lora_that_was_given() -> None:
    message = rejected("strength3=0.5,1")

    assert "strength3" in message and "2 --lora" in message


def test_a_y_axis_needs_an_x_axis() -> None:
    with pytest.raises(AxisError, match="--x"):
        check_axes((parse_axis("y", "seed=1,2"),), FACTS)


def test_at_least_one_axis_is_needed() -> None:
    with pytest.raises(AxisError, match="--x"):
        check_axes((), FACTS)


def test_the_cells_are_the_product_of_the_values() -> None:
    assert cell_count(axes("seed=1,2,3", "steps=10,20")) == 6
    assert cell_count(axes("seed=1,2,3")) == 3


def test_more_cells_than_the_limit_are_refused_with_the_count() -> None:
    values = ",".join(str(n) for n in range(11))
    message = rejected(f"seed={values}", f"steps={values}", "cfg=1,2")

    assert f"{MAX_CELLS}" in message and "cells" in message and "242" in message


def test_exactly_the_limit_is_allowed() -> None:
    ten = ",".join(str(n) for n in range(10))
    check_axes(axes(f"seed={ten}", f"steps={ten.replace('0', '10')}"), FACTS)


def test_prompt_search_and_replace_needs_the_first_value_in_the_prompt() -> None:
    check_axes(axes("prompt=red,blue,green"), FACTS)

    message = rejected("prompt=purple,blue")

    assert "purple" in message and "--prompt" in message


@pytest.mark.parametrize("name", ["weight", "method", "preset"])
def test_the_axes_of_the_merge_need_a_merge(name: str) -> None:
    assert "--merge" in rejected(f"{name}=a,b")


def test_the_model_axis_is_refused_with_a_merge() -> None:
    merging = AxisFacts("a cat", 0, merging=True, weight_options=())

    with pytest.raises(AxisError, match="--model"):
        check_axes(axes("model=/m/a.safetensors,/m/b.safetensors"), merging)


def test_the_model_axis_files_must_end_in_safetensors() -> None:
    assert ".safetensors" in rejected("model=/m/a.safetensors,/m/b.ckpt")


def test_the_weight_axis_refuses_the_other_ways_of_giving_weights() -> None:
    merging = AxisFacts("a cat", 0, merging=True, weight_options=("--preset",))

    with pytest.raises(AxisError, match="--preset"):
        check_axes(axes("weight=0.2,0.8"), merging)


def test_the_weight_axis_values_are_finite_numbers() -> None:
    merging = AxisFacts("a cat", 0, merging=True, weight_options=())

    with pytest.raises(AxisError, match="number"):
        check_axes(axes("weight=0.2,nan"), merging)
    check_axes(axes("weight=0.2,0.8"), merging)


def test_the_preset_axis_refuses_weights_text_and_random_seed() -> None:
    for option in ("--weights", "--random-seed"):
        merging = AxisFacts("a cat", 0, merging=True, weight_options=(option,))
        with pytest.raises(AxisError, match=option):
            check_axes(axes("preset=ramp_up,flat"), merging)
    check_axes(axes("preset=ramp_up,flat"), AxisFacts("a", 0, True, ("--preset",)))


@pytest.mark.parametrize("value", ["--5", "-", "5-", "1e3", "+5", "1.5", "٣", "9" * 21])
def test_a_seed_that_is_not_a_plain_whole_number_is_refused(value: str) -> None:
    message = rejected(f"seed={value},1")

    assert "whole number" in message and "at most 20 digits" in message


@pytest.mark.parametrize("value", ["-5", "0", "9" * 20])
def test_a_plain_whole_number_of_up_to_20_digits_is_accepted(value: str) -> None:
    check_axes(axes(f"steps={value},1"), FACTS)


def test_a_seed_of_thousands_of_digits_is_refused_without_converting_it() -> None:
    assert "whole number" in rejected(f"seed={'9' * 5000},1")


@pytest.mark.parametrize(
    ("spec", "first", "second"),
    [
        ("seed=1,01", "'1'", "'01'"),
        ("seed=1,-0,0", "'-0'", "'0'"),
        ("cfg=4,4.0", "'4'", "'4.0'"),
        ("strength1=0.5,0.50", "'0.5'", "'0.50'"),
        ("flow_shift=3,3e0", "'3'", "'3e0'"),
    ],
)
def test_numeric_values_that_are_equal_as_numbers_are_duplicates(
    spec: str, first: str, second: str
) -> None:
    message = rejected(spec)

    assert first in message and second in message and "same number" in message
