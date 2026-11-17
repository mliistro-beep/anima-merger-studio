"""Which of the lower and upper values count, and why one does not."""

from dataclasses import replace

from anima_merger.viewmodel.merge_bounds import BoundsState, bounds_state
from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource

PRESET_FORM = MergeForm(source=WeightsSource.PRESET, preset="ramp_up")


def test_a_preset_uses_both_values() -> None:
    assert bounds_state(PRESET_FORM) == BoundsState(True, True, True, "", False)


def test_random_weights_use_both_values() -> None:
    state = bounds_state(replace(PRESET_FORM, source=WeightsSource.RANDOM))

    assert state.applies and state.low_enabled and state.high_enabled and state.reason == ""


def test_typed_weights_have_no_bounds() -> None:
    state = bounds_state(replace(PRESET_FORM, source=WeightsSource.MANUAL))

    assert not state.applies


def test_without_a_preset_both_values_are_off_and_the_reason_says_what_to_do() -> None:
    state = bounds_state(replace(PRESET_FORM, preset=" "))

    assert state.applies and not state.low_enabled and not state.high_enabled
    assert "Choose a preset" in state.reason
    assert state.reason_in_simple_mode


def test_a_flat_preset_switches_only_the_lower_value_off() -> None:
    state = bounds_state(replace(PRESET_FORM, preset="flat"))

    assert not state.low_enabled and state.high_enabled
    assert "flat" in state.reason and "upper value" in state.reason
    assert not state.reason_in_simple_mode  # the lower value is not shown in Simple mode


def test_an_unknown_preset_keeps_both_values_on() -> None:
    state = bounds_state(replace(PRESET_FORM, preset="nope"))

    assert state.low_enabled and state.high_enabled
