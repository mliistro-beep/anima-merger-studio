"""A list of values read aloud: `28, 40 or 52` (no Qt)."""

from collections.abc import Sequence

from anima_merger.i18n import t


def or_list(items: Sequence[object]) -> str:
    """The items separated by commas with `or` before the last one; one item is itself."""
    names = [str(item) for item in items]
    if len(names) < 2:
        return "".join(names)
    return t("{head} or {last}", head=", ".join(names[:-1]), last=names[-1])
