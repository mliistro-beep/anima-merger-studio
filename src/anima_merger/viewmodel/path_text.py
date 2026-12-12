"""A path as the user types it (no Qt): `~` stands for the home folder, as in a shell.

Only `~` alone or followed by a separator is the user's own home; `~name` (the home of another
user) is left as it is, and so is a `~` anywhere else in the text. Nothing else is changed: the
text is not made absolute here (each form does that when it makes the command).

A name chosen in a save window gets the ending of the window's filter when it has none
(`with_filter_ending`): the windows give back the name as typed, and the checks refuse a file
without its ending.
"""

import os
import re
from pathlib import Path

# The one pattern of a filter such as "JSON files (*.json)"; a filter with more than one, or with
# "*", names no single ending.
_FILTER_PATTERNS = re.compile(r"\(([^()]*)\)\s*$")
_ONE_ENDING = re.compile(r"\*(\.[A-Za-z0-9_]+)")


def expand_home(text: str) -> str:
    """`text` with a leading `~` (alone, or before a separator) turned into the home folder;
    any other text is returned unchanged."""
    stripped = text.strip()
    if stripped == "~":
        return str(Path.home())
    separators = {"/", os.sep}
    if len(stripped) > 1 and stripped[0] == "~" and stripped[1] in separators:
        return str(Path.home()) + stripped[1:]
    return text


def with_filter_ending(chosen: str, file_filter: str) -> str:
    """`chosen` with the ending of `file_filter` added when its name has no ending.

    An ending of digits only (`mix_v1.5`) is part of the name, not an ending. A name with another
    ending, and a name that starts with a dot (`.`, `..`, `.json`), is left as it is, so the checks
    of the form say what is wrong with it.
    """
    name = re.split(r"[/\\]" if os.sep == "\\" else "/", chosen)[-1]  # Path would drop a "."
    if not name or name.startswith("."):
        return chosen
    match = _FILTER_PATTERNS.search(file_filter)
    patterns = match.group(1).split() if match else []
    ending = _ONE_ENDING.fullmatch(patterns[0]) if len(patterns) == 1 else None
    if ending is None:
        return chosen
    suffix = Path(name).suffix
    if suffix and not suffix[1:].isdigit():
        return chosen
    return chosen + ending.group(1)


def browse_start(current: str, input_path: str) -> str:
    """Where a Browse window opens: the path already in the field, else the folder of
    `input_path` (the input file of the same kind as the output, so a checkpoint is not saved
    among LoRAs; a leading `~` is the home folder; a folder is used as it is), else nothing and
    the window keeps its own last folder. A relative input, or one whose folder is gone, gives
    nothing."""
    if current.strip():
        return current.strip()
    text = expand_home(input_path).strip()
    if not text or not Path(text).is_absolute():
        return ""
    chosen = Path(text)
    folder = chosen if chosen.is_dir() else chosen.parent
    return str(folder) if folder.is_dir() else ""
