"""The language of the explanations: the system locale gives the default, the user may choose."""

from pathlib import Path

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


def test_the_language_of_a_settings_file_is_the_saved_choice(tmp_path: Path) -> None:
    from anima_merger.runtime.language import language_of_settings_file
    from anima_merger.runtime.settings import save_settings

    path = tmp_path / "settings.json"
    save_settings(path, Settings(explanation_language="it"))

    assert language_of_settings_file(path, "en_US") == "it"


def test_a_missing_settings_file_follows_the_system(tmp_path: Path) -> None:
    from anima_merger.runtime.language import language_of_settings_file

    assert language_of_settings_file(tmp_path / "none.json", "it_IT") == "it"
    assert language_of_settings_file(tmp_path / "none.json", "de_DE") == "en"


def test_an_unreadable_settings_file_follows_the_system(tmp_path: Path) -> None:
    from anima_merger.runtime.language import language_of_settings_file

    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")

    assert language_of_settings_file(path, "it_IT") == "it"


def test_a_settings_file_the_system_refuses_to_read_follows_the_system(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.runtime import language, settings

    def refuse(path: Path) -> Settings:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(settings, "load_settings", refuse)

    assert language.language_of_settings_file(tmp_path / "s.json", "it_IT") == "it"
    assert language.language_of_settings_file(tmp_path / "s.json", "de_DE") == "en"
