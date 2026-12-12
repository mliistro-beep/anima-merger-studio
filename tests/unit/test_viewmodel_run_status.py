"""The short line next to the run buttons that says why they are off (M4.10g, idea 1)."""

import pytest

from anima_merger.i18n import set_language
from anima_merger.viewmodel.run_status import run_status_text

REASON = "The form is being checked. Wait a moment."


def test_nothing_is_said_when_the_buttons_can_be_used() -> None:
    assert run_status_text(busy=False, blocker=None, problem_count=0) == ""


def test_a_running_job_comes_first() -> None:
    text = run_status_text(busy=True, blocker=REASON, problem_count=2)
    assert text == "A job of this page is running."


def test_one_problem_is_counted_in_the_singular() -> None:
    text = run_status_text(busy=False, blocker="Fix it.", problem_count=1)
    assert text == "First fix 1 thing, listed above."


def test_several_problems_are_counted_in_the_plural() -> None:
    text = run_status_text(busy=False, blocker="Fix it.", problem_count=3)
    assert text == "First fix 3 things, listed above."


def test_another_reason_is_said_as_it_is() -> None:
    assert run_status_text(busy=False, blocker=REASON, problem_count=0) == REASON


def test_a_negative_count_is_refused() -> None:
    with pytest.raises(ValueError, match="problem_count"):
        run_status_text(busy=False, blocker=REASON, problem_count=-1)


@pytest.mark.parametrize(
    ("busy", "count", "expected"),
    [
        (True, 0, "Un lavoro di questa pagina è in corso."),
        (False, 1, "Prima sistema 1 cosa, elencata qui sopra."),
        (False, 2, "Prima sistema 2 cose, elencate qui sopra."),
    ],
)
def test_the_texts_are_italian_in_the_italian_window(busy: bool, count: int, expected: str) -> None:
    set_language("it")
    assert run_status_text(busy=busy, blocker="x", problem_count=count) == expected
