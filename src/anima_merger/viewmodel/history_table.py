"""The table of the History page: one row per entry, newest first, filtered like
`anima-merger history list`.

Every text that comes from the journal (file names, errors) goes through `safe_text`, so a
control or invisible character in a name is shown, not obeyed. Times are local.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from anima_merger.cli_format import safe_text
from anima_merger.cli_history_format import duration_text
from anima_merger.history.model import HistoryEntry, Origin, Outcome
from anima_merger.history.search import HistoryQuery, search
from anima_merger.i18n import N_, t

COLUMNS = (
    N_("Started"),
    N_("Outcome"),
    N_("Command"),
    N_("Time taken"),
    N_("Written, or the error"),
)
OUTCOME_NAMES: dict[Outcome, str] = {
    "finished": N_("Finished"),
    "failed": N_("Failed"),
    "cancelled": N_("Cancelled"),
}
OUTCOME_CHOICES: tuple[tuple[str, Outcome | None], ...] = (
    (N_("Any outcome"), None),
    *((name, outcome) for outcome, name in OUTCOME_NAMES.items()),
)
ORIGIN_CHOICES: tuple[tuple[str, Origin | None], ...] = (
    (N_("Any origin"), None),
    (N_("Ran"), "run"),
    (N_("Added"), "added"),
)
ADDED: Final = N_("added")
ANY_COMMAND: Final = N_("Any command")
_SUMMARY_CHARS: Final = 120
_ELLIPSIS: Final = "..."


def column_titles() -> tuple[str, ...]:
    """The titles of the table's columns, in the language of the app."""
    return tuple(t(COLUMNS[index]) for index in range(len(COLUMNS)))


def outcome_name(outcome: Outcome) -> str:
    return t(OUTCOME_NAMES[outcome])


@dataclass(frozen=True)
class HistoryRow:
    entry_id: str
    cells: tuple[str, ...]


def _summary(entry: HistoryEntry) -> str:
    """The first file written (and how many more), else the error, else a dash."""
    if entry.outputs:
        more = len(entry.outputs) - 1 + entry.outputs_dropped
        name = safe_text(entry.outputs[0].path.name)
        return name if more == 0 else t("{name} (+{count} more)", name=name, count=more)
    if entry.error is not None:
        error = safe_text(entry.error)
        if len(error) > _SUMMARY_CHARS:
            return error[: _SUMMARY_CHARS - len(_ELLIPSIS)] + _ELLIPSIS
        return error
    return "-"


def table_rows(entries: Sequence[HistoryEntry]) -> tuple[HistoryRow, ...]:
    return tuple(
        HistoryRow(
            entry.id,
            (
                entry.started.astimezone().strftime("%Y-%m-%d %H:%M"),
                outcome_name(entry.outcome),
                entry.command,
                t(ADDED) if entry.origin == "added" else duration_text(entry.duration_s),
                _summary(entry),
            ),
        )
        for entry in entries
    )


def filtered(entries: Sequence[HistoryEntry], query: HistoryQuery) -> tuple[HistoryEntry, ...]:
    """The entries that match the search and the filters, in their order (`search` takes them
    oldest first and gives them newest first)."""
    return search(tuple(reversed(entries)), query)


def command_choices(entries: Sequence[HistoryEntry]) -> tuple[tuple[str, str | None], ...]:
    """ "Any command", then the commands the History holds, sorted (a name is not translated)."""
    commands = sorted({entry.command for entry in entries})
    return ((t(ANY_COMMAND), None), *((command, command) for command in commands))


def empty_text(*, total: int, shown: int) -> str:
    """Why the table is empty, or "" when it shows something."""
    if total == 0:
        return t(
            "The History is empty. Operations are recorded when they end, finished, failed or "
            "cancelled, from this window or from the terminal: merges, bakes, LoRA merges, "
            "resizes and extractions, conversions, remaps, conflict fixes, analyses, previews "
            "and grids."
        )
    if shown == 0:
        return t("No entry matches the search and the filters.")
    return ""
