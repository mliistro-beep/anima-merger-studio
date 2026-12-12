"""The note of Simple mode about hidden Advanced values, shared by the operation pages (no Qt)."""

from collections.abc import Sequence

from anima_merger.i18n import N_, t

_NOTE = N_(
    "Set in Advanced mode and still in use, though hidden now: {items}. They are not changed. "
    "Switch to Advanced mode to see or change them."
)


def hidden_note_text(found: Sequence[str]) -> str:
    """The note for the options in `found`, or "" when there are none."""
    return t(_NOTE, items="; ".join(found)) if found else ""
