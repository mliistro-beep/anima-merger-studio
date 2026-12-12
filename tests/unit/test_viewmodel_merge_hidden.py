"""What Simple mode must say about the Advanced options that are not at their default."""

from dataclasses import replace
from typing import Any

import pytest

from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource
from anima_merger.viewmodel.merge_hidden import hidden_changes, hidden_note

PRESET_FORM = MergeForm(source=WeightsSource.PRESET, preset="ramp_up")


def test_a_form_at_its_defaults_hides_nothing() -> None:
    assert hidden_changes(PRESET_FORM) == ()
    assert hidden_changes(MergeForm()) == ()
    assert hidden_note(PRESET_FORM) == ""


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"precision": "bf16"}, "precision bf16"),
        ({"keep_prefix": True}, "key prefix of A"),
        ({"new_blocks": "from_source"}, "new blocks: from_source"),
        ({"no_hash": True}, "no hashes"),
        ({"low": "0.2"}, "lower value 0.2"),
    ],
)
def test_each_changed_advanced_option_is_listed_once(changes: dict[str, Any], words: str) -> None:
    found = hidden_changes(replace(PRESET_FORM, **changes))

    assert len(found) == 1 and words in found[0]


def test_the_lower_value_is_listed_only_where_it_changes_the_command() -> None:
    flat = replace(PRESET_FORM, preset="flat", low="0.2")
    no_preset = replace(PRESET_FORM, preset="", low="0.2")
    unknown = replace(PRESET_FORM, preset="nope", low="0.2")

    assert hidden_changes(flat) == ()  # a flat preset ignores it: the command does not carry it
    assert hidden_changes(no_preset) == ()  # no preset: no bound is written
    assert len(hidden_changes(unknown)) == 1
    assert hidden_changes(replace(PRESET_FORM, low="  ")) == ()


def test_weights_that_are_not_a_preset_are_listed_with_their_text() -> None:
    manual = replace(PRESET_FORM, source=WeightsSource.MANUAL, weights_text="global=0.3")
    random = replace(PRESET_FORM, source=WeightsSource.RANDOM, seed="7", low="0.1")
    random_empty = replace(PRESET_FORM, source=WeightsSource.RANDOM)

    assert "global=0.3" in hidden_changes(manual)[0]
    assert "seed 7" in hidden_changes(random)[0]
    assert len(hidden_changes(random)) == 1  # the bounds belong to the same item
    assert "no seed yet" in hidden_changes(random_empty)[0]


def test_the_note_lists_everything_and_says_where_to_look() -> None:
    form = replace(PRESET_FORM, precision="fp16", no_hash=True)

    note = hidden_note(form)

    assert "precision fp16" in note and "no hashes" in note
    assert "Advanced mode" in note
    assert "not changed" in note
