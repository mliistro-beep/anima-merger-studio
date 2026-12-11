"""The choices of the Convert page that the chosen file cannot take (no Qt).

The page shows one line with their number (`unavailable_text`) and, on request, the full list
with the reason of each (`reasons_text`). The number is the length of the list of choices, never
counted back from the text shown, so a reason written on two lines is still one choice.
"""

from collections.abc import Sequence

from anima_merger.i18n import N_, t, tn
from anima_merger.viewmodel.convert_choices import Choice
from anima_merger.viewmodel.convert_form import ConvertOperation, operation_label

NOT_AVAILABLE = N_("Not available for this file:")


def unavailable_lines(
    operations: Sequence[Choice], switched_off: Sequence[tuple[str, str]]
) -> tuple[str, ...]:
    """One line per choice that is off: the operations first, then the values of the chosen
    operation (`switched_off`: label and reason of each value that is off)."""
    off_operations = tuple(
        f"- {operation_label(ConvertOperation(choice.value))}: {choice.reason}"
        for choice in operations
        if not choice.allowed
    )
    return (*off_operations, *(f"- {label}: {reason}" for label, reason in switched_off))


def reasons_text(lines: Sequence[str]) -> str:
    """The full list under its heading, or nothing when no choice is off."""
    return "\n".join([t(NOT_AVAILABLE), *lines]) if lines else ""


def unavailable_text(count: int) -> str:
    """The one line that says how many choices the file cannot take."""
    return tn(
        "{count} choice is not available for this file.",
        "{count} choices are not available for this file.",
        count,
    )
