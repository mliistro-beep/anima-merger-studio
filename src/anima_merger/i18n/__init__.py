"""The language of the window: `t` and `tn` give the text of an English source in the language
chosen at start, `N_` marks a text kept in a constant until it is shown.

English is the source: it needs no catalogue, and a text a catalogue lacks is shown in English
(the guard test `tests/unit/test_i18n_catalogue.py` is what catches a missing entry). The
language is set once at the start of the app, before the window is built, and not changed
while it runs. No Qt and no torch here, and nothing outside the standard library until a language
other than English is set: the launcher imports modules that call `t` before the venv exists.

A text is filled with `str.format` only when values are given, so a doubled brace (`{{`) is
allowed only in a text that has placeholders (it is not unescaped in a text filled with none).
"""

from dataclasses import dataclass
from functools import cache
from typing import Final

from anima_merger.i18n.errors import UnknownLanguage
from anima_merger.i18n.model import COUNT, Catalogue, empty_catalogue, texts_root
from anima_merger.i18n.plurals import PLURAL_RULES
from anima_merger.runtime.language import LANGUAGES, Language

__all__ = ["SOURCE_LANGUAGE", "N_", "current_language", "set_language", "t", "tn"]

SOURCE_LANGUAGE: Final[Language] = "en"


@dataclass(frozen=True, slots=True)
class _Current:
    language: Language
    catalogue: Catalogue


_current = _Current(SOURCE_LANGUAGE, empty_catalogue(SOURCE_LANGUAGE))


@cache
def _catalogue_of(language: Language) -> Catalogue:
    if language == SOURCE_LANGUAGE:
        return empty_catalogue(language)
    # Imported here: reading a catalogue needs pydantic, and English (the launcher, the CLI) never
    # reads one, so the launcher can run with the system Python before the venv exists.
    from anima_merger.i18n.catalogue import read_catalogue  # noqa: PLC0415

    return read_catalogue(texts_root(), language, PLURAL_RULES[language].forms)


def set_language(language: str) -> None:
    """Choose the language of every text from now on; UnknownLanguage for one the app does not
    have, MalformedCatalogue for texts that cannot be read (the language is then not changed)."""
    global _current
    for known in LANGUAGES:
        if known == language:
            _current = _Current(known, _catalogue_of(known))
            return
    raise UnknownLanguage(
        f"the app has no interface texts for the language {language!r}. Choose one of: "
        f"{', '.join(LANGUAGES)}"
    )


def current_language() -> Language:
    return _current.language


def N_(source: str) -> str:  # noqa: N802 - the name gettext tools know
    """Mark `source` for translation and return it unchanged: for texts held in a module
    constant, which `t` translates when they are shown (never call `t` at import time)."""
    return source


def _fill(text: str, source: str, values: dict[str, object]) -> str:
    if not values:
        return text
    try:
        return text.format(**values)
    except (KeyError, IndexError, ValueError):
        return source.format(**values)  # a damaged translation never breaks the window


def t(source: str, /, **values: object) -> str:
    """The translation of the English `source`, with its `{placeholders}` filled by `values`."""
    return _fill(_current.catalogue.texts.get(source, source), source, values)


def tn(singular: str, plural: str, count: int, /, **values: object) -> str:
    """The singular or plural form of a text for `count`; `{count}` is filled too."""
    current = _current  # one reading: the language and its catalogue stay together
    entry = current.catalogue.plurals.get(singular)
    english_index = PLURAL_RULES[SOURCE_LANGUAGE].index(count)
    forms: tuple[str, ...]
    if entry is None or entry.plural != plural:
        forms = (singular, plural)
        index = english_index
    else:
        forms = entry.forms
        index = PLURAL_RULES[current.language].index(count)
    source = (singular, plural)[english_index]
    return _fill(forms[index], source, {**values, COUNT: count})
