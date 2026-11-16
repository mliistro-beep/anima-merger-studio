"""The language of the explanations: the system locale gives the default, the user may choose."""

import pytest

from anima_merger.runtime.language import (
    LANGUAGES,
    effective_language,
    language_from_locale,
)
from anima_merger.runtime.settings import Settings


@pytest.mark.parametrize(
    "locale", ["it_IT", "it", "it_CH.UTF-8", "it-IT", "IT_it", "it_IT@euro", " it_IT "]
)
def test_italian_locales_give_italian(locale: str) -> None:
    assert language_from_locale(locale) == "it"


@pytest.mark.parametrize(
    "locale",
    ["en_US", "de_DE", "fr_FR", "C", "POSIX", "", None, "iti_XX", "ita", "i", "_IT", "\x00"],
)
def test_every_other_locale_gives_english(locale: str | None) -> None:
    assert language_from_locale(locale) == "en"


def test_the_languages_are_the_ones_of_the_guide() -> None:
    from anima_merger.guide import available_languages

    assert set(LANGUAGES) == set(available_languages())


def test_a_saved_choice_wins_over_the_system() -> None:
    settings = Settings(explanation_language="en")

    assert effective_language(settings, "it_IT") == "en"


def test_without_a_choice_the_system_decides() -> None:
    assert effective_language(Settings(), "it_IT") == "it"
    assert effective_language(Settings(), "de_DE") == "en"
