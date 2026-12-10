"""The state behind the block weights widget: sliders and compact text kept in sync."""

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.weights import MAX_WEIGHT
from anima_merger.core.weights_text import format_weights, parse_weights
from anima_merger.viewmodel.weights_edit import (
    NEUTRAL_TEXT,
    REPLACED_NOTE,
    WeightsEdit,
    slider_label,
)

BLOCK_COUNTS = (28, 40, 52)


def profile_of(blocks: int):  # type: ignore[no-untyped-def]
    return build_profile(GENERATIONS[blocks])


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_initial_state_is_neutral_with_one_slider_per_group(blocks: int) -> None:
    profile = profile_of(blocks)

    edit = WeightsEdit.initial(profile)

    assert edit.text == NEUTRAL_TEXT
    assert edit.message is None
    assert edit.profile is profile
    assert len(edit.slider_values()) == len(profile.block_order) == blocks + 4
    assert set(edit.slider_values()) == {1.0}


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_sliders_to_text_and_back_gives_the_same_values(blocks: int) -> None:
    profile = profile_of(blocks)
    edit = WeightsEdit.initial(profile)
    for index in range(len(profile.block_order)):
        edit = edit.with_slider(index, round(index / 100, 3))
    assert edit.message is None

    again = WeightsEdit.initial(profile).with_text(edit.text)

    assert again.slider_values() == edit.slider_values()
    assert parse_weights(profile, edit.text) == edit.weights
    assert edit.text == format_weights(edit.weights)


@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_text_to_sliders_follows_the_cli_syntax(blocks: int) -> None:
    profile = profile_of(blocks)

    edit = WeightsEdit.initial(profile).with_text(f"global=0.5, blocks.0-{blocks // 2}=0.2")

    values = dict(zip(profile.block_order, edit.slider_values(), strict=True))
    assert values["blocks.0"] == 0.2
    assert values[f"blocks.{blocks // 2}"] == 0.2
    assert values[f"blocks.{blocks - 1}"] == 0.5
    assert values["final_layer"] == 0.5


def test_a_plain_list_is_read_too() -> None:
    profile = profile_of(28)
    text = ",".join(["0.25"] * len(profile.block_order))

    edit = WeightsEdit.initial(profile).with_text(text)

    assert set(edit.slider_values()) == {0.25}
    assert edit.text == text


def test_an_invalid_text_keeps_the_last_valid_state_and_gives_the_message() -> None:
    good = WeightsEdit.initial(profile_of(28)).with_text("global=0.5")

    bad = good.with_text("global=abc")

    assert bad.weights is good.weights
    assert bad.text == good.text
    assert bad.message is not None and "not a number" in bad.message


def test_a_valid_change_clears_the_message() -> None:
    bad = WeightsEdit.initial(profile_of(28)).with_text("nonsense")
    assert bad.message is not None

    assert bad.with_text("global=2").message is None


def test_a_slider_value_beyond_the_limit_is_refused_with_a_message() -> None:
    edit = WeightsEdit.initial(profile_of(28))

    refused = edit.with_slider(3, MAX_WEIGHT + 1)

    assert refused.weights is edit.weights
    assert refused.message is not None


def test_a_slider_wins_over_a_range_and_components_stay_in_the_text() -> None:
    profile = profile_of(28)
    edit = WeightsEdit.initial(profile).with_text("global=1, blocks.0-9=0.3, mlp=0.5")
    index = profile.block_order.index("blocks.4")

    changed = edit.with_slider(index, 0.9)

    assert changed.slider_values()[index] == 0.9
    assert "mlp=0.5" in changed.text
    assert changed.weights.component_factor("mlp") == 0.5


def test_a_slider_index_outside_the_list_is_a_programming_error() -> None:
    edit = WeightsEdit.initial(profile_of(28))

    with pytest.raises(IndexError):
        edit.with_slider(999, 0.5)


def test_the_original_state_is_never_changed() -> None:
    edit = WeightsEdit.initial(profile_of(28))

    edit.with_slider(0, 0.1)
    edit.with_text("global=3")

    assert edit.text == NEUTRAL_TEXT


@pytest.mark.parametrize("name", ["ramp_up", "ramp_down", "flat", "central_blocks"])
def test_a_preset_sets_every_slider_and_the_text(name: str) -> None:
    profile = profile_of(40)

    edit = WeightsEdit.initial(profile).with_preset(name)

    assert edit.message is None
    assert len(edit.slider_values()) == len(profile.block_order)
    assert WeightsEdit.initial(profile).with_text(edit.text).slider_values() == edit.slider_values()


def test_a_preset_respects_the_bounds() -> None:
    edit = WeightsEdit.initial(profile_of(28)).with_preset("ramp_up", low=0.2, high=0.8)

    assert min(edit.slider_values()) == pytest.approx(0.2)
    assert max(edit.slider_values()) == pytest.approx(0.8)


def test_a_wrong_preset_or_bounds_give_a_message() -> None:
    edit = WeightsEdit.initial(profile_of(28))

    assert edit.with_preset("nope").message is not None
    assert edit.with_preset("flat", low=1.0, high=0.0).message is not None


def test_changing_the_block_count_keeps_the_text_when_it_still_fits() -> None:
    edit = WeightsEdit.initial(profile_of(40)).with_text("global=0.5, blocks.0-9=0.2")

    moved = edit.for_profile(profile_of(28))

    assert moved.text == edit.text
    assert moved.message is None
    assert len(moved.slider_values()) == 32


def test_changing_the_block_count_resets_with_a_notice_when_the_text_does_not_fit() -> None:
    edit = WeightsEdit.initial(profile_of(52)).with_text("blocks.45=0.2")

    moved = edit.for_profile(profile_of(28))

    assert moved.text == NEUTRAL_TEXT
    assert moved.message is not None and "28" in moved.message


def test_the_same_profile_returns_the_same_state() -> None:
    edit = WeightsEdit.initial(profile_of(28)).with_text("global=0.5")

    assert edit.for_profile(profile_of(28)) is edit


def test_slider_labels_are_short() -> None:
    profile = profile_of(28)

    assert slider_label(profile, "blocks.7") == "7"
    assert slider_label(profile, "final_layer") == "final_layer"


def test_leaving_a_valid_text_applies_it_like_typing() -> None:
    edit = WeightsEdit.initial(profile_of(28)).with_text_on_leave("global=0.5")

    assert edit.message is None and edit.text == "global=0.5"


def test_leaving_an_invalid_text_says_it_was_replaced_by_the_last_valid_weights() -> None:
    start = WeightsEdit.initial(profile_of(28)).with_text("global=0.5")

    edit = start.with_text_on_leave("global=abc")

    assert edit.message is not None
    assert "not a number" in edit.message and edit.message.endswith(REPLACED_NOTE)
    assert "last valid" in REPLACED_NOTE
    assert edit.text == "global=0.5" and edit.weights == start.weights


# -- an editor that may stay empty (the Merge page: no weights until the user gives them) -----


def test_an_empty_state_has_no_text_and_shows_neutral_sliders() -> None:
    profile = profile_of(28)

    edit = WeightsEdit.empty(profile)

    assert edit.text == ""
    assert edit.may_be_empty
    assert set(edit.slider_values()) == {1.0}
    assert edit.message is None


def test_an_empty_text_is_accepted_only_where_it_may_be_empty() -> None:
    profile = profile_of(28)
    typed = WeightsEdit.empty(profile).with_text("global=0.5")

    emptied = typed.with_text("   ")
    refused = WeightsEdit.initial(profile).with_text("")

    assert typed.text == "global=0.5" and typed.may_be_empty
    assert emptied.text == "" and emptied.message is None
    assert refused.text == NEUTRAL_TEXT and refused.message is not None


def test_a_slider_moved_in_an_empty_state_gives_a_text_and_keeps_the_flag() -> None:
    edit = WeightsEdit.empty(profile_of(28)).with_slider(0, 0.5)

    assert edit.text != ""
    assert edit.may_be_empty


def test_an_empty_state_stays_empty_for_another_block_count() -> None:
    edit = WeightsEdit.empty(profile_of(28)).for_profile(profile_of(40))

    assert edit.text == "" and edit.may_be_empty and edit.message is None
    assert edit.profile.block_count == 40
