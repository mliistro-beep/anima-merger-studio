"""The styles the pages share, so that an error or a warning looks the same everywhere."""

ERROR_STYLE = "color: #b00020;"
WARNING_STYLE = "color: #8a5a00;"
# A button whose action reaches beyond the selected item (Keep only this epoch): bold, with an
# amber border, readable on a light or a dark theme.
STRESSED_BUTTON_STYLE = (
    "QPushButton { font-weight: bold; border: 2px solid #d08a1c; border-radius: 4px; "
    "padding: 4px 10px; background: palette(button); color: palette(button-text); } "
    "QPushButton:hover { background: palette(midlight); } "
    "QPushButton:pressed { background: palette(mid); } "
    "QPushButton:disabled { border-color: palette(mid); color: palette(placeholder-text); }"
)
