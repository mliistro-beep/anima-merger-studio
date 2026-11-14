"""The files of a ready-to-use command line, written so that pasting it does what it says.

Shared by the commands that print a line to run next (`compat` suggests `compat-fix`, and
`compat-fix` suggests `compat`). A path is quoted for a shell; one that starts with a dash is
written `./name`, so the parser does not read it as an option; and one with characters `safe_text`
would change (control characters, escapes, text-direction and zero-width characters, bytes that are
not valid UTF-8) is not shown ready at all, because the shown text would not be the file name.
Only strings and `safe_text` are used: no torch, no pydantic.
"""

import shlex
from pathlib import Path

from anima_merger.cli_format import safe_text

UNUSUAL_NAME_NOTE = (
    "the file name has unusual characters, so the command is not shown ready: type the names "
    "by hand"
)


def ready_path(path: Path) -> str | None:
    """`path` as it can be pasted in a shell command, or None when its text would be changed by
    `safe_text` (the line is then not shown ready: see `UNUSUAL_NAME_NOTE`)."""
    text = str(path)
    if safe_text(text) != text:
        return None
    if text.startswith("-"):
        text = f"./{text}"
    return shlex.quote(text)
