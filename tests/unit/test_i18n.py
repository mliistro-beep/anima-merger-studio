"""The interface texts: lookup in the language, fallback to English, placeholders, plurals, and a
catalogue that is damaged."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from anima_merger import i18n
from anima_merger.i18n import (
    N_,
    SOURCE_LANGUAGE,
    current_language,
    set_language,
    t,
    tn,
)
from anima_merger.i18n.catalogue import read_catalogue
from anima_merger.i18n.errors import I18nError, MalformedCatalogue, UnknownLanguage
from anima_merger.i18n.model import Catalogue, placeholders
from anima_merger.i18n.plurals import PLURAL_RULES
from anima_merger.runtime.language import LANGUAGES

FORMS = 2

ITALIAN = """
[[text]]
source = "Settings"
text = "Impostazioni"

[[text]]
source = "Saved in {path}."
text = "Salvato in {path}."

[[plural]]
source = "{count} job"
plural = "{count} jobs"
forms = ["un lavoro", "{count} lavori"]
"""


@pytest.fixture
def italian(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A small Italian catalogue of the test, in place of the real texts of the app."""
    write_catalogue(tmp_path, "test.toml", ITALIAN)
    monkeypatch.setattr(i18n, "texts_root", lambda: tmp_path)
    i18n._catalogue_of.cache_clear()
    yield
    i18n._catalogue_of.cache_clear()


def write_catalogue(root: Path, name: str, content: str, language: str = "it") -> Path:
    folder = root / language
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(content, encoding="utf-8")
    return root


# -- lookup ----------------------------------------------------------------------------------


def test_the_default_language_is_english_and_texts_are_unchanged() -> None:
    assert current_language() == "en"
    assert SOURCE_LANGUAGE == "en"
    assert t("Queue") == "Queue"


def test_a_text_is_translated_in_italian(italian: None) -> None:
    set_language("it")

    assert current_language() == "it"
    assert t("Settings") == "Impostazioni"


def test_a_text_missing_from_the_catalogue_falls_back_to_english(
    italian: None,
) -> None:
    set_language("it")

    assert t("A text no catalogue has") == "A text no catalogue has"


def test_going_back_to_english_shows_english(
    italian: None,
) -> None:
    set_language("it")
    set_language("en")

    assert t("Settings") == "Settings"


def test_an_unknown_language_is_refused_and_the_current_one_stays(
    italian: None,
) -> None:
    set_language("it")

    with pytest.raises(UnknownLanguage, match="'fr'"):
        set_language("fr")

    assert current_language() == "it"


def test_n_marks_a_text_and_returns_it_unchanged() -> None:
    assert N_("Settings") == "Settings"


# -- placeholders ----------------------------------------------------------------------------


def test_placeholders_are_filled_in_english() -> None:
    assert t("Job {name} ended", name="x") == "Job x ended"


def test_placeholders_are_filled_in_italian(
    italian: None,
) -> None:
    set_language("it")

    assert t("Saved in {path}.", path="/a") == "Salvato in /a."


def test_a_damaged_translation_never_breaks_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    broken = Catalogue("it", {"Hello {name}": "Ciao {nome}"}, {})
    monkeypatch.setattr(i18n, "_current", i18n._Current("it", broken))

    assert t("Hello {name}", name="Ann") == "Hello Ann"


def test_placeholders_of_a_text() -> None:
    assert placeholders("{a} and {b.c} and {d[0]} {a}") == {"a", "b", "d"}
    assert placeholders("no placeholder") == frozenset()
    with pytest.raises(ValueError, match="expected"):
        placeholders("a stray { brace")


# -- plurals ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("count", "expected"), [(1, "1 file"), (0, "0 files"), (3, "3 files")])
def test_plurals_in_english(count: int, expected: str) -> None:
    assert tn("{count} file", "{count} files", count) == expected


@pytest.mark.parametrize(
    ("count", "expected"), [(1, "un lavoro"), (0, "0 lavori"), (5, "5 lavori")]
)
def test_plurals_in_italian(italian: None, count: int, expected: str) -> None:
    set_language("it")

    assert tn("{count} job", "{count} jobs", count) == expected


def test_a_plural_text_missing_from_the_catalogue_uses_the_english_forms(
    italian: None,
) -> None:
    set_language("it")

    assert tn("{count} unknown", "{count} unknowns", 2) == "2 unknowns"
    assert tn("{count} unknown", "{count} unknowns", 1) == "1 unknown"


def test_a_plural_with_other_english_forms_than_the_entry_is_not_translated(
    italian: None,
) -> None:
    set_language("it")

    assert tn("{count} job", "{count} other jobs", 2) == "2 other jobs"


def test_plural_texts_take_other_values_too() -> None:
    assert tn("{count} of {total} job", "{count} of {total} jobs", 2, total=9) == "2 of 9 jobs"


def test_every_language_has_a_plural_rule_with_valid_indexes() -> None:
    for language in LANGUAGES:
        rule = PLURAL_RULES[language]
        assert rule.forms >= 1
        assert all(0 <= rule.index(n) < rule.forms for n in (-1, 0, 1, 2, 5, 100))


# -- reading a catalogue ---------------------------------------------------------------------

GOOD = """
[[text]]
source = "Hello {name}"
text = "Ciao {name}"

[[plural]]
source = "{count} job"
plural = "{count} jobs"
forms = ["un lavoro", "{count} lavori"]
"""


def test_a_good_catalogue_is_read(tmp_path: Path) -> None:
    root = write_catalogue(tmp_path, "a.toml", GOOD)

    catalogue = read_catalogue(root, "it", FORMS)

    assert catalogue.texts["Hello {name}"] == "Ciao {name}"
    assert catalogue.plurals["{count} job"].forms == ("un lavoro", "{count} lavori")
    assert catalogue.plurals["{count} job"].plural == "{count} jobs"


def test_files_are_read_in_name_order_and_files_that_are_not_toml_are_ignored(
    tmp_path: Path,
) -> None:
    write_catalogue(tmp_path, "b.toml", '[[text]]\nsource = "B"\ntext = "b"\n')
    write_catalogue(tmp_path, "a.toml", '[[text]]\nsource = "A"\ntext = "a"\n')
    write_catalogue(tmp_path, "notes.txt", "not a catalogue")

    catalogue = read_catalogue(tmp_path, "it", FORMS)

    assert list(catalogue.texts) == ["A", "B"]


def test_a_missing_language_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(UnknownLanguage, match="'it'"):
        read_catalogue(tmp_path, "it", FORMS)


@pytest.mark.parametrize(
    ("content", "fragment"),
    [
        ("this is [not toml", "not valid TOML"),
        ('[[text]]\nsource = "A"\n', "does not follow the format"),
        ('[[text]]\nsource = "A"\ntext = "a"\nextra = 1\n', "does not follow the format"),
        ('[[text]]\nsource = ""\ntext = "a"\n', "does not follow the format"),
        ('[[text]]\nsource = "A {x}"\ntext = "a"\n', "changes the placeholders"),
        ('[[text]]\nsource = "A"\ntext = "a {x}"\n', "changes the placeholders"),
        ('[[text]]\nsource = "A {"\ntext = "a"\n', "stray brace"),
        (
            '[[text]]\nsource = "A"\ntext = "a"\n\n[[text]]\nsource = "A"\ntext = "b"\n',
            "appears twice",
        ),
        ('[[plural]]\nsource = "A"\nplural = "As"\nforms = ["a"]\n', "gives 1 forms"),
        (
            '[[plural]]\nsource = "A"\nplural = "As"\nforms = ["a", "b", "c"]\n',
            "gives 3 forms",
        ),
        (
            '[[plural]]\nsource = "A"\nplural = "As"\nforms = ["a", "{other}"]\n',
            "which the source does not have",
        ),
        (
            '[[plural]]\nsource = "A"\nplural = "As"\nforms = ["a", "b"]\n\n'
            '[[plural]]\nsource = "A"\nplural = "Zs"\nforms = ["a", "b"]\n',
            "appears twice",
        ),
    ],
)
def test_a_malformed_catalogue_is_refused_with_an_explanation(
    tmp_path: Path, content: str, fragment: str
) -> None:
    root = write_catalogue(tmp_path, "bad.toml", content)

    with pytest.raises(MalformedCatalogue, match="it/bad.toml") as raised:
        read_catalogue(root, "it", FORMS)

    assert fragment in str(raised.value)
    assert isinstance(raised.value, I18nError)


def test_a_duplicate_across_two_files_is_refused(tmp_path: Path) -> None:
    write_catalogue(tmp_path, "a.toml", '[[text]]\nsource = "A"\ntext = "a"\n')
    write_catalogue(tmp_path, "b.toml", '[[text]]\nsource = "A"\ntext = "b"\n')

    with pytest.raises(MalformedCatalogue, match="it/b.toml"):
        read_catalogue(tmp_path, "it", FORMS)


def test_a_file_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "it"
    folder.mkdir()
    (folder / "a.toml").write_bytes(b'[[text]]\nsource = "A"\ntext = "\xff"\n')

    with pytest.raises(MalformedCatalogue, match="not valid TOML"):
        read_catalogue(tmp_path, "it", FORMS)


def test_a_file_that_cannot_be_read_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "it"
    (folder / "a.toml").mkdir(parents=True)  # a folder named like a file: reading it fails

    with pytest.raises(MalformedCatalogue, match="cannot be read"):
        read_catalogue(tmp_path, "it", FORMS)


class _UnreadableFolder:
    """A catalogue root whose folders cannot be looked at (permissions, a broken disk)."""

    def __init__(self, fail_on: str) -> None:
        self._fail_on = fail_on

    def __truediv__(self, name: str) -> "_UnreadableFolder":
        return self

    def is_dir(self) -> bool:
        if self._fail_on == "is_dir":
            raise PermissionError(13, "Permission denied")
        return True

    def iterdir(self) -> Iterator[object]:
        raise PermissionError(13, "Permission denied")


@pytest.mark.parametrize("fail_on", ["is_dir", "iterdir"])
def test_an_unreadable_catalogue_folder_is_a_typed_error(fail_on: str) -> None:
    with pytest.raises(MalformedCatalogue, match="cannot be read") as raised:
        read_catalogue(_UnreadableFolder(fail_on), "it", FORMS)  # type: ignore[arg-type]

    assert "Permission denied" in str(raised.value)


def test_the_catalogue_of_the_app_is_read_once_for_the_language() -> None:
    set_language("it")
    set_language("it")

    assert t("Settings") == "Impostazioni"
