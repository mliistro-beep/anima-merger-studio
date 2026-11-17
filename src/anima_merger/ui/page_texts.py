"""The words every operation page shares: why its buttons are off and what an unexpected
failure says."""

from anima_merger.core.errors import AnimaMergerError

RECIPE_FILTER = "Safetensors models (*.safetensors)"
CHECKING_TIP = "The form is being checked. Wait a moment."
FIX_TIP = "Fix what the list above says first."
RECIPE_TIP = "A recipe is being read. Wait until it is in the form."
UNEXPECTED = (
    "Something unexpected stopped this ({kind}). Try again; if it happens again, report it."
)
FORM_UNCHECKED = (
    "The form could not be checked (something unexpected happened). Change a field and try "
    "again; if it happens again, report it."
)


def problem_text(result: object, doing: str) -> str:
    """The message of a failure of a background call: ours as it is, any other one as the
    unexpected-failure sentence (its technical text is never shown)."""
    if isinstance(result, AnimaMergerError):
        return str(result)
    return UNEXPECTED.format(kind=doing)
