"""The words every operation page shares: why its buttons are off and what an unexpected
failure says. Each text is an `N_` constant here and a function that gives it in the language of
the app, so the pages never hold a text to translate that this module owns."""

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import N_, t

_CHECKING_TIP = N_("The form is being checked. Wait a moment.")
_FIX_TIP = N_("Fix what the list above says first.")
_CHECK_TIP = N_(
    "Run all the safety checks and show what they find, with the size estimate and the disk "
    "space. Nothing is written."
)
_RECIPE_TIP = N_("A recipe is being read. Wait until it is in the form.")
_UNEXPECTED_READING = N_(
    "Something unexpected stopped reading the recipe. Try again; if it happens again, report it."
)
_UNEXPECTED_LOADING = N_(
    "Something unexpected stopped loading the recipe. Try again; if it happens again, report it."
)
_FORM_UNCHECKED = N_(
    "The form could not be checked (something unexpected happened). Change a field and try "
    "again; if it happens again, report it."
)


def checking_tip() -> str:
    return t(_CHECKING_TIP)


def fix_tip() -> str:
    return t(_FIX_TIP)


def check_tip() -> str:
    return t(_CHECK_TIP)


def recipe_tip() -> str:
    return t(_RECIPE_TIP)


def form_unchecked_text() -> str:
    return t(_FORM_UNCHECKED)


def unexpected_reading_text() -> str:
    return t(_UNEXPECTED_READING)


def unexpected_loading_text() -> str:
    return t(_UNEXPECTED_LOADING)


def problem_text(result: object, unexpected: str) -> str:
    """The message of a failure of a background call: ours as it is, any other one as the
    `unexpected` sentence, already in the language of the app (the technical text of the
    failure is never shown)."""
    if isinstance(result, AnimaMergerError):
        return str(result)
    return unexpected
