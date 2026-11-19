"""The choices of a LoRA form that are one of the command's words: the check shared by the Merge
LoRA and Resize LoRA forms (no Qt).

A value that is not in the list (a mode, a metadata mode, a LoRA format or a precision) is refused
with a sentence that names the field's kind of value and lists the ones that exist. The failure is
an `InvalidChoice` with the field it is about; each form turns it into its own error.
"""

from typing import Final

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.i18n import N_, t
from anima_merger.viewmodel.listing import or_list

__all__ = ["InvalidChoice", "check_choice"]

_CHOICE_TEXTS: Final = {
    "mode": N_("{value} is not a mode. Choose one from the list: {choices}"),
    "metadata": N_("{value} is not a metadata mode. Choose one from the list: {choices}"),
    "format": N_("{value} is not a LoRA format. Choose one from the list: {choices}"),
    "precision": N_("{value} is not a precision. Choose one from the list: {choices}"),
}


class InvalidChoice(AnimaMergerError):
    """A value that is not one of the command's; `field` names the field it is about."""

    def __init__(self, message: str, field: str) -> None:
        super().__init__(message)
        self.field = field


def check_choice(value: str, choices: tuple[str, ...], field: str) -> None:
    """Refuse a `value` of `field` (mode, metadata, format or precision) not in `choices`."""
    if value not in choices:
        raise InvalidChoice(
            t(_CHOICE_TEXTS[field], value=short_text(value), choices=or_list(choices)), field
        )
