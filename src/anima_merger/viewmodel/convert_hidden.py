"""The Advanced option that Simple mode hides but that is not at its default (no Qt).

Hiding an option keeps its value, so the command of a Simple-mode page can still carry what was
set in Advanced mode. The page lists it in a note, so that nothing hidden changes the command
without being said. Nothing is reset. Only the operation that is chosen counts: a value kept for
another operation does not reach the command.
"""

from anima_merger.i18n import N_, t
from anima_merger.viewmodel.convert_form import AUTOMATIC, ConvertForm, ConvertOperation

_NOTE = N_(
    "Set in Advanced mode and still in use, though hidden now: {items}. They are not changed. "
    "Switch to Advanced mode to see or change them."
)


def hidden_changes(form: ConvertForm) -> tuple[str, ...]:
    """Each Advanced option of `form` that is used and not at its default, in words."""
    if form.operation is ConvertOperation.REMAP and form.source_blocks.strip() != AUTOMATIC:
        return (
            t(
                "the LoRA is taken as made for {blocks} blocks",
                blocks=form.source_blocks.strip(),
            ),
        )
    return ()


def hidden_note(form: ConvertForm) -> str:
    """The note for Simple mode, or "" when nothing hidden differs from its default."""
    found = hidden_changes(form)
    return t(_NOTE, items="; ".join(found)) if found else ""
