"""The short line next to the run buttons of a page that says why they are off (no Qt).

The list of what to fix sits on the left under the fields, while the buttons sit on the far right:
in a wide window the two are far apart. This line, next to the buttons, says the reason in a few
words, or nothing when the buttons can be used.
"""

from anima_merger.i18n import N_, t, tn

BUSY_STATUS = N_("A job of this page is running.")


def run_status_text(*, busy: bool, blocker: str | None, problem_count: int) -> str:
    """The line for the run buttons: a running job of the page first, then the number of
    problems of the form when they are what keeps the buttons off (`problem_count`, 0 when
    the reason is another), else `blocker` as it is; empty when nothing keeps them off."""
    if problem_count < 0:
        raise ValueError(f"problem_count must not be negative, not {problem_count}")
    if busy:
        return t(BUSY_STATUS)
    if blocker is None:
        return ""
    if problem_count:
        return tn(
            "First fix {count} thing, listed above.",
            "First fix {count} things, listed above.",
            problem_count,
        )
    return blocker
