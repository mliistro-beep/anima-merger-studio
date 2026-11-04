"""Neutral presets by position, linear interpolation along the blocks, seeded random weights."""

import random

import pytest

from anima_merger.core.weights import BlockWeights, block_groups
from anima_merger.core.weights_errors import InvalidWeightValue, UnknownWeightName
from anima_merger.core.weights_presets import PRESETS, interpolate, preset_weights, random_weights
from tests.unit.weights_helpers import BLOCK_COUNTS, advice_smoke_check, profile_of

CLAIMS = (
    "structure",
    "detail",
    "style",
    "composition",
    "pose",
    "color",
    "colour",
    "anatomy",
    "texture",
    "layout",
    "face",
    "background",
)


def block_values(weights: BlockWeights) -> list[float]:
    return [weights.group_weight(name) for name in block_groups(weights.profile)]


def all_values(weights: BlockWeights) -> dict[str, float]:
    return {name: weights.group_weight(name) for name in weights.profile.block_order}


def test_the_presets_are_data_with_neutral_names_and_descriptions() -> None:
    assert set(PRESETS) == {
        "flat",
        "initial_blocks",
        "central_blocks",
        "final_blocks",
        "ramp_up",
        "ramp_down",
    }
    for name, preset in PRESETS.items():
        assert preset.name == name
        text = f"{preset.name} {preset.description}".lower()
        assert not [word for word in CLAIMS if word in text]
        assert "position" in preset.description.lower()
        assert preset.description.endswith(".")


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
@pytest.mark.parametrize("name", sorted(PRESETS))
def test_every_preset_sets_every_slider_in_range_for_every_generation(
    blocks: int, name: str
) -> None:
    profile = profile_of(blocks)
    weights = preset_weights(profile, name)
    assert [entry for entry, _ in weights.blocks] == list(profile.block_order)
    assert all(0.0 <= value <= 1.0 for value in all_values(weights).values())


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_flat_is_one_everywhere(blocks: int) -> None:
    assert set(all_values(preset_weights(profile_of(blocks), "flat")).values()) == {1.0}


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_ramp_up_goes_linearly_from_zero_to_one(blocks: int) -> None:
    values = block_values(preset_weights(profile_of(blocks), "ramp_up"))
    assert values[0] == 0.0
    assert values[-1] == 1.0
    assert values == pytest.approx([i / (blocks - 1) for i in range(blocks)])


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_ramp_down_is_the_mirror_of_ramp_up(blocks: int) -> None:
    up = block_values(preset_weights(profile_of(blocks), "ramp_up"))
    down = block_values(preset_weights(profile_of(blocks), "ramp_down"))
    assert down == pytest.approx(up[::-1])
    assert (down[0], down[-1]) == (1.0, 0.0)


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_windows_cover_a_third_of_the_blocks_by_position(blocks: int) -> None:
    initial = block_values(preset_weights(profile_of(blocks), "initial_blocks"))
    central = block_values(preset_weights(profile_of(blocks), "central_blocks"))
    final = block_values(preset_weights(profile_of(blocks), "final_blocks"))
    for values in (initial, central, final):
        assert set(values) == {0.0, 1.0}
        assert abs(values.count(1.0) - blocks / 3) <= 1
    assert initial[0] == 1.0 and initial[-1] == 0.0
    assert central[0] == 0.0 and central[blocks // 2] == 1.0 and central[-1] == 0.0
    assert final[0] == 0.0 and final[-1] == 1.0
    assert initial.index(0.0) == initial.count(1.0)  # one run at the start
    assert [a + b + c for a, b, c in zip(initial, central, final, strict=True)] == [1.0] * blocks


def test_the_extras_before_the_blocks_take_the_first_value_and_the_last_group_the_last() -> None:
    profile = profile_of(28)
    up = all_values(preset_weights(profile, "ramp_up"))
    assert up["x_embedder"] == up["t_embedder"] == up["llm_adapter"] == 0.0
    assert up["final_layer"] == 1.0
    initial = all_values(preset_weights(profile, "initial_blocks"))
    assert initial["x_embedder"] == 1.0
    assert initial["final_layer"] == 0.0


def test_the_presets_say_that_llm_adapter_is_set_by_position_and_to_verify() -> None:
    for name, preset in PRESETS.items():
        if name == "flat":
            continue
        text = preset.description
        assert "llm_adapter" in text and "cross-attention" in text
        assert "to verify" in text and "anima-format.md" in text


def test_a_preset_can_be_scaled_between_low_and_high() -> None:
    values = block_values(preset_weights(profile_of(28), "ramp_up", low=0.2, high=0.8))
    assert values[0] == pytest.approx(0.2)
    assert values[-1] == pytest.approx(0.8)
    flat = preset_weights(profile_of(28), "flat", low=0.2, high=0.8)
    assert set(all_values(flat).values()) == {0.8}


def test_an_unknown_preset_lists_the_valid_names() -> None:
    with pytest.raises(UnknownWeightName) as info:
        preset_weights(profile_of(28), "structure")
    assert "ramp_up" in str(info.value)
    assert advice_smoke_check(str(info.value))


def test_preset_bounds_beyond_the_limit_are_refused() -> None:
    with pytest.raises(InvalidWeightValue):
        preset_weights(profile_of(28), "flat", high=11.0)


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_interpolate_is_linear_from_start_to_end(blocks: int) -> None:
    weights = interpolate(profile_of(blocks), 0.2, 0.8)
    expected = [0.2 + 0.6 * i / (blocks - 1) for i in range(blocks)]
    assert block_values(weights) == pytest.approx(expected)
    values = all_values(weights)
    assert values["x_embedder"] == 0.2
    assert values["final_layer"] == 0.8


def test_interpolate_allows_a_falling_or_negative_line() -> None:
    values = block_values(interpolate(profile_of(28), 1.0, -1.0))
    assert values[0] == 1.0
    assert values[-1] == -1.0
    assert values[13] > values[14]


def test_interpolate_refuses_values_beyond_the_limit() -> None:
    with pytest.raises(InvalidWeightValue):
        interpolate(profile_of(28), 0.0, float("nan"))


def test_random_weights_are_pinned_to_the_mersenne_twister_stream() -> None:
    # random.Random(0).random() gives 0.8444218515250481, 0.7579544029403025, 0.420571580830845,
    # 0.25891675029296335, 0.5112747213686085: the draws go in slider order, rounded to 3 digits.
    weights = random_weights(profile_of(28), 0)
    first = [weights.group_weight(name) for name in profile_of(28).block_order[:5]]
    assert first == [0.844, 0.758, 0.421, 0.259, 0.511]
    other = random_weights(profile_of(40), 42)
    first = [other.group_weight(name) for name in profile_of(40).block_order[:5]]
    assert first == [0.639, 0.025, 0.275, 0.223, 0.736]


def test_random_weights_use_the_bounds_linearly() -> None:
    weights = random_weights(profile_of(28), 0, low=0.2, high=0.6)
    first = [weights.group_weight(name) for name in profile_of(28).block_order[:3]]
    assert first == [0.538, 0.503, 0.368]


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_same_seed_profile_and_bounds_give_identical_values(blocks: int) -> None:
    one = random_weights(profile_of(blocks), 7, low=-0.5, high=1.5)
    two = random_weights(profile_of(blocks), 7, low=-0.5, high=1.5)
    assert one == two
    assert random_weights(profile_of(blocks), 8, low=-0.5, high=1.5) != one


def test_random_weights_stay_inside_the_bounds_and_set_every_slider() -> None:
    profile = profile_of(52)
    for seed in range(50):
        weights = random_weights(profile, seed, low=-0.25, high=0.75)
        assert [name for name, _ in weights.blocks] == list(profile.block_order)
        assert all(-0.25 <= v <= 0.75 for v in all_values(weights).values())


def test_random_weights_with_equal_bounds_are_constant() -> None:
    assert set(all_values(random_weights(profile_of(28), 3, low=0.5, high=0.5)).values()) == {0.5}


def test_random_weights_do_not_touch_the_global_random_state() -> None:
    random.seed(123)
    before = random.getstate()
    random_weights(profile_of(28), 5)
    assert random.getstate() == before


@pytest.mark.parametrize("seed", [1.5, "1", None, True])
def test_a_seed_that_is_not_a_whole_number_is_refused(seed: object) -> None:
    with pytest.raises(InvalidWeightValue) as info:
        random_weights(profile_of(28), seed)  # type: ignore[arg-type]
    assert advice_smoke_check(str(info.value))


def test_large_seeds_are_valid_and_negative_ones_refused() -> None:
    assert random_weights(profile_of(28), 2**80) == random_weights(profile_of(28), 2**80)
    assert random_weights(profile_of(28), 0) != random_weights(profile_of(28), 1)
    with pytest.raises(InvalidWeightValue) as info:
        random_weights(profile_of(28), -5)
    assert "-5" in str(info.value) and "0 or more" in str(info.value)


@pytest.mark.parametrize(("low", "high"), [(0.8, 0.2), (float("nan"), 1.0), (0.0, 50.0)])
def test_bad_random_bounds_are_refused(low: float, high: float) -> None:
    with pytest.raises(InvalidWeightValue) as info:
        random_weights(profile_of(28), 0, low=low, high=high)
    assert advice_smoke_check(str(info.value))


def test_a_preset_refuses_a_lower_bound_above_the_upper_one_like_random_weights() -> None:
    with pytest.raises(InvalidWeightValue, match="above the upper"):
        preset_weights(profile_of(28), "ramp_up", low=0.9, high=0.1)
    # a falling shape is what ramp_down is for; the same bounds as a ramp_up are not it
    assert preset_weights(profile_of(28), "ramp_down", low=0.1, high=0.9) is not None
    preset_weights(profile_of(28), "ramp_up", low=0.5, high=0.5)  # equal bounds are fine
