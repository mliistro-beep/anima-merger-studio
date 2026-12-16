"""The texts of Informazioni and the notice "Before you start" (M5r8a)."""

from pathlib import Path

import pytest

import anima_merger
from anima_merger.about.notice import (
    AUTHOR,
    NOTICE_VERSION,
    accept_notice,
    credits_text,
    license_text,
    notice_accepted,
    notice_text,
)
from anima_merger.runtime.language import LANGUAGES, Language
from anima_merger.runtime.settings import InvalidSettings, Settings, load_settings

ROOT = Path(anima_merger.__file__).resolve().parents[2]


def test_the_license_inside_the_app_is_the_license_of_the_repository() -> None:
    assert license_text() == (ROOT / "LICENSE").read_text(encoding="utf-8")


def test_the_credits_inside_the_app_are_the_notices_of_the_repository() -> None:
    assert credits_text() == (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("language", LANGUAGES)
def test_the_notice_says_no_warranty_and_names_the_model_license(language: Language) -> None:
    text = notice_text(language)
    assert "GPL" in text and "CircleStone Labs Non-Commercial License" in text
    assert "NVIDIA Open Model License" in text and "Civitai" in text
    assert "R, X" in text and "PG-13" in text


def test_the_italian_notice_labels_the_model_terms_to_check() -> None:
    assert "da verificare" in notice_text("it")
    assert "garanzia" in notice_text("it")


def test_the_author_is_named() -> None:
    assert AUTHOR == "Mauro Liistro"


def test_a_new_settings_file_has_not_accepted_the_notice(tmp_path: Path) -> None:
    assert not notice_accepted(tmp_path / "settings.json")


def test_accepting_saves_the_version_of_the_text(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"

    accept_notice(path)

    assert load_settings(path).accepted_notice == NOTICE_VERSION
    assert notice_accepted(path)


def test_an_older_text_accepted_asks_again(tmp_path: Path) -> None:
    from anima_merger.runtime.settings import save_settings

    path = tmp_path / "settings.json"
    save_settings(path, Settings(accepted_notice=NOTICE_VERSION + 1))
    assert not notice_accepted(path)


def test_a_damaged_settings_file_has_not_accepted(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")
    assert not notice_accepted(path)


def test_accepting_keeps_the_other_settings(tmp_path: Path) -> None:
    from anima_merger.runtime.settings import save_settings

    path = tmp_path / "settings.json"
    save_settings(path, Settings(civitai_sites="com"))

    accept_notice(path)

    assert load_settings(path).civitai_sites == "com"


def test_accepting_with_a_damaged_settings_file_fails_clearly(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(InvalidSettings):
        accept_notice(path)


def test_a_version_out_of_range_is_refused() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(accepted_notice=0)
