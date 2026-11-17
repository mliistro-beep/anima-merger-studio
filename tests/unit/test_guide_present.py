"""A card as the lines a window shows; a missing card is a message, never an error."""

import pytest

from anima_merger.guide import load_guide
from anima_merger.guide.present import SECTION_HEADINGS, card_view, card_words, view_of_card


def test_an_option_card_has_title_and_the_sections_in_order() -> None:
    guide = load_guide("en")
    card = guide.option_card("merge", "method")

    view = view_of_card(guide, card)

    assert view.found
    assert view.title == card.title
    headings = [section.heading for section in view.sections]
    assert headings[0] == SECTION_HEADINGS["en"]["what"]
    assert SECTION_HEADINGS["en"]["effect"] in headings
    assert SECTION_HEADINGS["en"]["when"] in headings
    assert headings[-1] == SECTION_HEADINGS["en"]["reliability"]
    assert view.sections[-1].text == guide.label(card.reliability)


def test_the_values_are_listed_with_their_own_label() -> None:
    guide = load_guide("en")
    card = next(c for c in guide.cards_of("merge", "option") if c.values)

    view = view_of_card(guide, card)

    assert [v.name for v in view.values] == [v.name for v in card.values or ()]
    first = card.values[0] if card.values else None
    assert first is not None
    assert view.values[0].reliability == guide.label(first.reliability)
    assert view.values[0].text == first.text


def test_a_card_without_values_or_details_leaves_them_out() -> None:
    guide = load_guide("en")
    card = next(c for c in guide.cards_of("merge") if c.values is None and c.details is None)

    view = view_of_card(guide, card)

    assert view.values == ()
    assert SECTION_HEADINGS["en"]["details"] not in [s.heading for s in view.sections]


def test_a_card_with_details_shows_them() -> None:
    guide = load_guide("en")
    card = next(c for c in guide.cards_of("merge") if c.details is not None)

    view = view_of_card(guide, card)

    assert card.details in [s.text for s in view.sections]


def test_the_same_key_reads_in_italian_with_italian_headings() -> None:
    it = card_view("it", "merge.method")
    en = card_view("en", "merge.method")

    assert it.found and en.found
    assert it.title != en.title
    assert it.sections[0].heading == SECTION_HEADINGS["it"]["what"]
    assert en.sections[0].heading == SECTION_HEADINGS["en"]["what"]


def test_an_unknown_key_gives_a_message_and_no_error() -> None:
    view = card_view("en", "merge.nothing-like-this")

    assert not view.found
    assert "no explanation" in view.message
    assert view.sections == ()
    assert view.title


def test_an_unknown_language_gives_a_message_and_no_error() -> None:
    view = card_view("xx", "merge.method")

    assert not view.found
    assert "xx" in view.message


def test_a_malformed_key_value_gives_a_message() -> None:
    view = card_view("en", "")

    assert not view.found and view.message


def test_the_plain_text_of_a_view_holds_every_part() -> None:
    view = card_view("en", "merge.method")

    text = view.as_text()

    assert view.title in text
    assert all(s.text in text for s in view.sections)


def test_the_text_of_a_missing_card_is_its_message() -> None:
    view = card_view("en", "merge.nothing-like-this")

    assert view.as_text() == f"{view.title}\n\n{view.message}"


@pytest.mark.parametrize("language", ["it", "en"])
def test_every_card_of_a_language_can_be_shown(language: str) -> None:
    guide = load_guide(language)

    for key in guide.card_keys():
        assert card_view(language, key).found


def test_every_language_of_the_app_has_its_headings() -> None:
    from anima_merger.guide import available_languages

    assert set(available_languages()) <= set(SECTION_HEADINGS)


def test_the_text_of_a_card_without_values_has_no_values_block() -> None:
    guide = load_guide("en")
    card = next(c for c in guide.cards_of("merge") if c.values is None)

    text = view_of_card(guide, card).as_text()

    assert text.startswith(card.title)
    assert SECTION_HEADINGS["en"]["values"] not in text


def test_the_words_of_a_card_are_its_first_section_in_the_language_asked() -> None:
    english = card_words("en", "merge.limit.no-preset")
    italian = card_words("it", "merge.limit.no-preset")

    assert english == load_guide("en").card("merge.limit.no-preset").what
    assert italian == load_guide("it").card("merge.limit.no-preset").what
    assert english != italian


def test_the_words_of_a_missing_card_are_the_message_not_an_error() -> None:
    words = card_words("en", "merge.limit.nothing-here")

    assert "There is no explanation" in words
    assert "There is no explanation" in card_words("xx", "merge.limit.no-preset")
