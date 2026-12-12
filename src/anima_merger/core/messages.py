"""Helpers that build the messages shown to the user, shared by the architecture and LoRA errors.

Every message names the file (escaped with repr, like core/io.py), says what is wrong and what
the user can do about it. Keys read from a file are shortened before they are echoed.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.core.io import short_text
from anima_merger.i18n import t

_SHOWN_ITEMS = 3


def message(path: Path, problem: str, advice: str) -> str:
    """`'path': problem. advice` with the path escaped like in core/io.py."""
    return f"{str(path)!r}: {problem}. {advice}"


def message_t(path: Path, problem: str, advice: str, **values: object) -> str:
    """`message` for texts of the window: `problem` and `advice` are English `N_` texts, shown in
    the language of the app and filled with `values` (their `{placeholders}`). The CLI never sets
    a language, so it keeps printing English."""
    return t(
        "{path}: {problem}. {advice}",
        path=repr(str(path)),
        problem=t(problem, **values),
        advice=t(advice, **values),
    )


def count_phrase(singular: str, plural: str, keys: Sequence[str]) -> str:
    """`3 plural (for example 'a', 'b', 'c')`: the count, and at most a few keys, shortened.

    `singular` is used when there is exactly one key (`1 singular (for example 'a')`), so the
    grammar holds for any count: `count_phrase("key that matches", "keys that match", ...)`.
    """
    shown = ", ".join(short_text(key) for key in keys[:_SHOWN_ITEMS])
    noun = singular if len(keys) == 1 else plural
    return f"{len(keys)} {noun} (for example {shown})"
