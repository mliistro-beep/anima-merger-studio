"""What the terminal can show: colour support (NO_COLOR, tty, TERM, COLORTERM) and its width."""

import shutil
from collections.abc import Mapping
from enum import StrEnum

DEFAULT_WIDTH = 80
MIN_WIDTH = 20  # narrower than this is not worth wrapping for


class ColorMode(StrEnum):
    NONE = "none"  # no colours: the characters ▁▂▃▄▅▆▇█
    ANSI256 = "ansi256"
    TRUECOLOR = "truecolor"


def detect_color_mode(env: Mapping[str, str], *, is_tty: bool) -> ColorMode:
    """The colours to use: none when `NO_COLOR` is set to something (no-color.org), when the
    output is not a terminal or the terminal is `dumb`; truecolor when `COLORTERM` says so;
    256 colours when `TERM` names them; otherwise none."""
    if env.get("NO_COLOR") or not is_tty:
        return ColorMode.NONE
    term = env.get("TERM", "")
    if term == "dumb":
        return ColorMode.NONE
    if env.get("COLORTERM", "").lower() in ("truecolor", "24bit"):
        return ColorMode.TRUECOLOR
    return ColorMode.ANSI256 if "256color" in term else ColorMode.NONE


def terminal_width(env: Mapping[str, str]) -> int:
    """The width to wrap to: `COLUMNS` if it is a positive number (anything else is ignored), else
    the terminal's, else 80; at least `MIN_WIDTH`."""
    try:
        columns = int(env["COLUMNS"])
    except (KeyError, ValueError):
        columns = 0
    if columns < 1:
        columns = shutil.get_terminal_size((DEFAULT_WIDTH, 24)).columns
    return max(columns, MIN_WIDTH)
