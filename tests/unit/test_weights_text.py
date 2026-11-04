"""The compact weights string: the named form, the plain list, and what is refused."""

import pytest

from anima_merger.core.weights import BlockWeights
from anima_merger.core.weights_errors import InvalidWeightValue, WeightsError, WeightsTextError
from anima_merger.core.weights_text import (
    MAX_TEXT_CHARS,
    format_weight_list,
    format_weights,
    parse_weights,
)
from tests.unit.weights_helpers import BLOCK_COUNTS, advice_smoke_check, profile_of

MLP5 = "blocks.5.mlp.layer1.weight"


def test_the_named_form_sets_every_kind_of_level() -> None:
    weights = parse_weights(
        profile_of(28),
        f"global=0.5, blocks.0-10=0.3, blocks.12=0.9, final_layer=0.1, mlp=0.8, {MLP5}=0.25",
    )
    expected = (
        BlockWeights(profile_of(28))
        .with_global(0.5)
        .with_range(0, 10, 0.3)
        .with_block(12, 0.9)
        .with_block("final_layer", 0.1)
        .with_component("mlp", 0.8)
        .with_tensor(MLP5, 0.25)
    )
    assert weights == expected


def test_the_named_form_ignores_spaces_and_the_order_of_items() -> None:
    one = parse_weights(profile_of(28), " mlp = 0.8 ,global=0.5")
    two = parse_weights(profile_of(28), "global=0.5,mlp=0.8")
    assert one == two


def test_negative_and_exponent_numbers_are_read() -> None:
    weights = parse_weights(profile_of(28), "global=-0.5, blocks.1=1e-3, blocks.2=+2")
    assert weights.global_weight == -0.5
    assert weights.group_weight("blocks.1") == 0.001
    assert weights.group_weight("blocks.2") == 2.0


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_plain_list_is_one_value_per_entry_of_the_slider_order(blocks: int) -> None:
    profile = profile_of(blocks)
    values = [round(0.01 * index, 2) for index in range(len(profile.block_order))]
    weights = parse_weights(profile, ",".join(str(v) for v in values))
    assert [weights.group_weight(name) for name in profile.block_order] == values
    assert weights.global_weight == 1.0


def test_the_plain_list_may_have_spaces_after_commas() -> None:
    profile = profile_of(28)
    text = ", ".join(["0.5"] * len(profile.block_order))
    assert parse_weights(profile, text).group_weight("blocks.27") == 0.5


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_a_list_with_the_wrong_count_says_expected_and_found(blocks: int) -> None:
    profile = profile_of(blocks)
    expected = len(profile.block_order)
    with pytest.raises(WeightsTextError) as info:
        parse_weights(profile, ",".join(["0.5"] * (expected - 1)))
    text = str(info.value)
    assert f"expected {expected}" in text
    assert f"found {expected - 1}" in text
    assert advice_smoke_check(text)


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_named_form_round_trips_exactly(blocks: int) -> None:
    weights = (
        BlockWeights(profile_of(blocks))
        .with_global(0.1 + 0.2)
        .with_range(0, 9, -1.5)
        .with_block(12, 1 / 3)
        .with_block("llm_adapter", 0.0)
        .with_component("adaln", 1e-7)
        .with_tensor(MLP5, 10.0)
    )
    text = format_weights(weights)
    assert parse_weights(profile_of(blocks), text) == weights
    assert format_weights(parse_weights(profile_of(blocks), text)) == text


def test_the_neutral_weights_format_as_a_global_weight_only() -> None:
    assert format_weights(BlockWeights(profile_of(28))) == "global=1.0"


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_list_form_round_trips_exactly(blocks: int) -> None:
    profile = profile_of(blocks)
    original = parse_weights(
        profile, ",".join(f"{i / 7:.4f}" for i in range(len(profile.block_order)))
    )
    text = format_weight_list(original)
    assert len(text.split(",")) == len(profile.block_order)
    assert parse_weights(profile, text) == original


def test_the_list_form_folds_ranges_and_the_global_weight_into_values() -> None:
    weights = BlockWeights(profile_of(28)).with_global(0.5).with_range(0, 3, 0.1)
    values = [float(v) for v in format_weight_list(weights).split(",")]
    order = profile_of(28).block_order
    assert values[order.index("blocks.2")] == 0.1
    assert values[order.index("blocks.9")] == 0.5
    assert values[order.index("final_layer")] == 0.5


def test_the_list_form_refuses_what_it_cannot_hold() -> None:
    weights = BlockWeights(profile_of(28)).with_component("mlp", 0.5)
    with pytest.raises(WeightsTextError) as info:
        format_weight_list(weights)
    assert advice_smoke_check(str(info.value))
    with pytest.raises(WeightsTextError):
        format_weight_list(BlockWeights(profile_of(28)).with_tensor(MLP5, 0.5))


@pytest.mark.parametrize(
    "text",
    [
        "global=0.5, nope=0.3",
        "blocks.5-99=0.5",
        "blocks.28=0.5",
        "blocks.10-5=0.5",
        "blocks.0-10=0.1, blocks.5-8=0.2",
        "global=1, global=2",
        "blocks.3=1, blocks.3=2",
        "blocks.0-3=1, blocks.0-3=2",
        "mlp=1, mlp=2",
        "global=abc",
        "global=nan",
        "global=0x10",
        "global=1_0",
        "global=0,5",
        "global=",
        "=0.5",
        "global=0.5,",
        "global 0.5, mlp=1",
        "0.5, global=1",
        "blocks.0-=0.5",
        "pos_embedder.seq=0.5",
        "",
        "   ",
    ],
)
def test_bad_text_is_a_typed_error_that_advice_smoke_check(text: str) -> None:
    with pytest.raises(WeightsError) as info:
        parse_weights(profile_of(28), text)
    assert advice_smoke_check(str(info.value))


def test_a_copied_tensor_in_text_is_refused_on_a_generation_that_has_it() -> None:
    with pytest.raises(WeightsError) as info:
        parse_weights(profile_of(40), "pos_embedder.seq=0.5")
    assert "copied" in str(info.value)


def test_values_beyond_the_limit_are_refused_in_text() -> None:
    for text in ("global=10.5", "global=1e999", "blocks.1=-11"):
        with pytest.raises(InvalidWeightValue):
            parse_weights(profile_of(28), text)


def test_a_bad_range_names_the_valid_blocks() -> None:
    with pytest.raises(WeightsError) as info:
        parse_weights(profile_of(28), "blocks.5-99=0.5")
    assert "0 to 27" in str(info.value)


def test_a_reversed_range_says_so() -> None:
    with pytest.raises(WeightsError) as info:
        parse_weights(profile_of(28), "blocks.10-5=0.5")
    assert "10-5" in str(info.value)
    assert "reversed" in str(info.value)


def test_a_comma_decimal_gets_a_hint_about_the_point() -> None:
    with pytest.raises(WeightsTextError) as info:
        parse_weights(profile_of(28), "global=0,5")
    assert "point" in str(info.value)
    with pytest.raises(WeightsTextError) as info2:
        parse_weights(profile_of(28), "0,5,0,3")
    assert "point" in str(info2.value)


def test_the_unknown_name_error_lists_what_is_valid() -> None:
    with pytest.raises(WeightsTextError) as info:
        parse_weights(profile_of(28), "nope=0.5")
    text = str(info.value)
    for word in ("global", "mlp", "llm_adapter", "blocks.N"):
        assert word in text


def test_a_huge_input_is_refused_without_being_echoed() -> None:
    with pytest.raises(WeightsTextError) as info:
        parse_weights(profile_of(28), "x" * (MAX_TEXT_CHARS + 1))
    assert len(str(info.value)) < 400
    assert advice_smoke_check(str(info.value))


def test_a_huge_name_is_shortened_in_the_message() -> None:
    with pytest.raises(WeightsTextError) as info:
        parse_weights(profile_of(28), "n" * 5000 + "=0.5")
    assert len(str(info.value)) < 600


def test_a_text_that_is_not_a_string_is_a_typed_error() -> None:
    with pytest.raises(WeightsTextError):
        parse_weights(profile_of(28), None)  # type: ignore[arg-type]
