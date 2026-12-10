"""The card of an option names, on a line of its own, the option of the command line (M4.10d1):
the text of the card speaks of the field of the page, this line of the terminal."""

import pytest

from anima_merger.guide import available_languages, load_guide
from anima_merger.guide.command_line import command_line_of
from anima_merger.guide.present import SECTION_HEADINGS, card_view


def test_an_option_is_named_with_its_two_dashes() -> None:
    assert command_line_of("merge.method", "en") == "--method"


def test_a_positional_argument_is_named_by_its_placeholder() -> None:
    assert command_line_of("inspect.paths", "en") == "argument PATH"
    assert command_line_of("inspect.paths", "it") == "argomento PATH"


def test_a_key_that_is_not_an_argument_has_no_command_line() -> None:
    assert command_line_of("merge.limit.memory", "en") is None
    assert command_line_of("errors.error.writing", "en") is None
    assert command_line_of("nothing", "en") is None


def test_the_card_of_an_option_shows_the_line_and_copies_it_after_the_title() -> None:
    view = card_view("it", "merge.method")

    assert view.command_line_heading == SECTION_HEADINGS["it"]["command_line"]
    assert view.command_line == "--method"
    lines = view.as_text().splitlines()
    assert lines[1] == f"{SECTION_HEADINGS['it']['command_line']}: --method"


def test_a_limit_card_has_no_command_line() -> None:
    guide = load_guide("en")
    card = guide.cards_of("merge", "limit")[0]

    view = card_view("en", card.key)

    assert view.command_line == ""
    assert view.as_text().splitlines()[1] == ""


@pytest.mark.parametrize("language", available_languages())
def test_every_option_card_has_its_command_line(language: str) -> None:
    guide = load_guide(language)
    for command in guide.commands():
        for card in guide.cards_of(command, "option"):
            assert command_line_of(card.key, language), card.key
