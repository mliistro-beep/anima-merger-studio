"""The "?" of a form shared by several commands follow the command shown (the Preview page).

A button made with a key of `generate` (the Image mode) opens the card of the same option of the
command of the mode, when that command has one; else it keeps the card of `generate`.
"""

from PySide6.QtWidgets import QWidget

from anima_merger.guide import load_guide
from anima_merger.ui.widgets.help_card import HelpButton

BASE_COMMAND = "generate"


def follow_command(widget: QWidget, command: str) -> None:
    """Point every "?" of `widget` made for `generate` at the card of `command`."""
    keys = load_guide("en").cards  # the keys are the same in every language
    for button in widget.findChildren(HelpButton):
        base = button.base_key()
        base_command, _, name = base.partition(".")
        if base_command != BASE_COMMAND:
            continue
        wanted = f"{command}.{name}"
        button.set_key(wanted if wanted in keys else base)
