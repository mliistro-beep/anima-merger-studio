"""M1.7: the stamp that records a generation remap in the metadata of a LoRA."""

import pytest

from anima_merger.core.remap_stamp import (
    ASSUMED_KEY,
    FROM_KEY,
    TO_KEY,
    RemapStamp,
    read_stamp,
    with_stamp,
)


def test_the_keys_are_namespaced_and_say_what_they_hold() -> None:
    assert FROM_KEY == "anima_merger.remapped_from_blocks"
    assert TO_KEY == "anima_merger.remapped_to_blocks"


def test_no_stamp_is_not_unreadable() -> None:
    assert read_stamp({"ss_network_dim": "2"}) == (None, False)


def test_a_stamp_written_is_read_back_and_other_entries_are_kept() -> None:
    metadata = with_stamp({"note": "x"}, RemapStamp(28, 52))
    assert metadata == {"note": "x", FROM_KEY: "28", TO_KEY: "52"}
    assert read_stamp(metadata) == (RemapStamp(28, 52), False)


def test_writing_a_stamp_replaces_an_old_one_and_does_not_change_the_input() -> None:
    old = {FROM_KEY: "28", TO_KEY: "40"}
    assert with_stamp(old, RemapStamp(28, 52)) == {FROM_KEY: "28", TO_KEY: "52"}
    assert old == {FROM_KEY: "28", TO_KEY: "40"}


@pytest.mark.parametrize(
    "metadata",
    [
        {FROM_KEY: "28"},
        {TO_KEY: "40"},
        {FROM_KEY: "28", TO_KEY: "forty"},
        {FROM_KEY: "-28", TO_KEY: "40"},
        {FROM_KEY: " 28", TO_KEY: "40"},
        {FROM_KEY: "28", TO_KEY: "41"},  # not a generation
        {FROM_KEY: "27", TO_KEY: "40"},
        {FROM_KEY: "40", TO_KEY: "40"},  # a remap goes up
        {FROM_KEY: "52", TO_KEY: "40"},
        {FROM_KEY: "２８", TO_KEY: "40"},  # non-ASCII digits
        {FROM_KEY: "9" * 5000, TO_KEY: "40"},
    ],
)
def test_a_damaged_stamp_is_reported_unreadable_and_ignored(metadata: dict[str, str]) -> None:
    assert read_stamp(metadata) == (None, True)


def test_a_guess_is_written_as_a_third_key_and_read_back() -> None:
    metadata = with_stamp({"note": "x"}, RemapStamp(28, 52, assumed=True))
    assert metadata == {"note": "x", FROM_KEY: "28", TO_KEY: "52", ASSUMED_KEY: "1"}
    assert read_stamp(metadata) == (RemapStamp(28, 52, assumed=True), False)


def test_writing_a_stamp_that_is_not_a_guess_removes_an_old_guess_flag() -> None:
    old = {FROM_KEY: "28", TO_KEY: "40", ASSUMED_KEY: "1"}
    assert with_stamp(old, RemapStamp(28, 52)) == {FROM_KEY: "28", TO_KEY: "52"}


@pytest.mark.parametrize("flag", ["0", "yes", "", "11"])
def test_a_guess_flag_other_than_1_makes_the_stamp_unreadable(flag: str) -> None:
    assert read_stamp({FROM_KEY: "28", TO_KEY: "40", ASSUMED_KEY: flag}) == (None, True)


def test_a_guess_flag_without_a_stamp_is_unreadable() -> None:
    assert read_stamp({ASSUMED_KEY: "1"}) == (None, True)
