"""The language of the explanations (the cards of `guide/`): it, or en.

The default comes from the language of the system; what the user chose in the settings wins.
"""

import re
from typing import TYPE_CHECKING, Final, Literal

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
