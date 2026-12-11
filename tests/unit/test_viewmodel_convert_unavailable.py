"""The choices of the Convert page that a file cannot take, as data (M4.10g2, idea 2)."""

import pytest

from anima_merger.i18n import set_language
from anima_merger.viewmodel.convert_choices import Choice
from anima_merger.viewmodel.convert_unavailable import (
    reasons_text,
    unavailable_lines,
    unavailable_text,
)

OPERATIONS = (
    Choice("precision", True, ""),
    Choice("format", False, "only for LoRA files."),
    Choice("remap", False, "a checkpoint is not remapped."),
)


def test_the_operations_that_are_off_come_first_then_the_values() -> None:
    lines = unavailable_lines(OPERATIONS, (("fp8", "only for checkpoints."),))
    assert lines == (
        "- Change the LoRA format: only for LoRA files.",
        "- Remap a LoRA to a larger generation: a checkpoint is not remapped.",
        "- fp8: only for checkpoints.",
    )


def test_a_reason_with_a_line_break_is_still_one_choice() -> None:
    lines = unavailable_lines((), (("fp8", "first line\n- not a choice"),))
    assert len(lines) == 1


def test_no_choice_off_gives_no_lines_and_no_text() -> None:
    assert unavailable_lines((Choice("precision", True, ""),), ()) == ()
    assert reasons_text(()) == ""


def test_the_reasons_have_a_heading() -> None:
    assert reasons_text(("- a: b",)) == "Not available for this file:\n- a: b"


@pytest.mark.parametrize(
    ("count", "english", "italian"),
    [
        (
            1,
            "1 choice is not available for this file.",
            "1 scelta non è disponibile per questo file.",
        ),
        (
            3,
            "3 choices are not available for this file.",
            "3 scelte non sono disponibili per questo file.",
        ),
    ],
)
def test_the_line_counts_the_choices(count: int, english: str, italian: str) -> None:
    assert unavailable_text(count) == english
    set_language("it")
    assert unavailable_text(count) == italian
