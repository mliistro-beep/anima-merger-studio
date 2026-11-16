"""The language of the explanations (the cards of `guide/`): it, or en.

The default comes from the language of the system; what the user chose in the settings wins.
"""

import re
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from anima_merger.core.errors import AnimaMergerError

if TYPE_CHECKING:
    from anima_merger.runtime.settings import Settings

type Language = Literal["it", "en"]
LANGUAGES: Final[tuple[Language, ...]] = ("it", "en")
DEFAULT_LANGUAGE: Final[Language] = "en"

_LANGUAGE_PART = re.compile(r"[A-Za-z]+")


def language_from_locale(locale_name: str | None) -> Language:
    """`it` for an Italian locale (`it_IT`, `it_CH.UTF-8`, `it-IT`), `en` for anything else."""
    match = _LANGUAGE_PART.match((locale_name or "").strip())
    if match is not None and match.group().lower() == "it":
        return "it"
    return DEFAULT_LANGUAGE


def effective_language(settings: "Settings", locale_name: str | None) -> Language:
    """The language the explanations are shown in: the saved choice, else the system's."""
    chosen = settings.explanation_language
    return chosen if chosen is not None else language_from_locale(locale_name)


def language_of_settings_file(settings_path: Path, locale_name: str | None) -> Language:
    """The language of the explanations for the settings file as it is now; a file that cannot
    be read (damaged, or refused by the system) follows the system (the Settings page is where
    the user sees that problem)."""
    from anima_merger.runtime.settings import Settings, load_settings

    try:
        settings = load_settings(settings_path)
    except (AnimaMergerError, OSError):
        settings = Settings()
    return effective_language(settings, locale_name)
