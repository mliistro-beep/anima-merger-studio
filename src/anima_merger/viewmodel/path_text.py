"""A path as the user types it (no Qt): `~` stands for the home folder, as in a shell.

Only `~` alone or followed by a separator is the user's own home; `~name` (the home of another
user) is left as it is, and so is a `~` anywhere else in the text. Nothing else is changed: the
text is not made absolute here (each form does that when it makes the command).
"""

import os
from pathlib import Path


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
