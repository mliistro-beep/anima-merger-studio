"""What the `history` command prints: the list of entries and the detail of one.

Every text that comes from the journal (paths, arguments, errors) goes through `safe_text`, so a
control character in a file name cannot drive the terminal. Times are shown in the local time
zone of the computer.
"""

from collections.abc import Sequence
from datetime import datetime
from typing import Final

from anima_merger.cli_format import format_size, safe_text
from anima_merger.history.add_file import AddOutcome
from anima_merger.history.journal import Journal
from anima_merger.history.model import HistoryEntry
from anima_merger.jobs.spec import equivalent_command

SHORT_ID_CHARS: Final = 8
_SUMMARY_CHARS: Final = 70
_MINUTE: Final = 60
_HOUR: Final = 3600
_ELLIPSIS: Final = "..."

EMPTY = (
    "The History is empty: operations are recorded when they end (merge, bake, LoRA merge, "
    "resize and extraction, convert, remap, conflict fix, analyses, previews and grids), "
    "from the window or from the terminal."
)
ADDED = "added"
ADDED_LINES = (
    "Added to the History from the file on {when}: no command ran, so the time is the one of "
    "the file and the duration is not known",
)
NOT_ADDED = "Not added: {reason}"
NOTHING_FOUND = "No entry of the History matches. Try 'anima-merger history list --limit 0'."


def _when(started: datetime, *, seconds: bool = False) -> str:
    return started.astimezone().strftime("%Y-%m-%d %H:%M:%S" if seconds else "%Y-%m-%d %H:%M")


def duration_text(seconds: float) -> str:
    """`12.5 s`, `3 min 05 s`, `1 h 02 min`."""
    if seconds < _MINUTE:
        return f"{seconds:.1f} s"
    whole = int(seconds)
    if whole < _HOUR:
        return f"{whole // _MINUTE} min {whole % _MINUTE:02d} s"
    return f"{whole // _HOUR} h {whole % _HOUR // _MINUTE:02d} min"


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - len(_ELLIPSIS)] + _ELLIPSIS


def _summary(entry: HistoryEntry) -> str:
    """What the line says after the times: the first file written, else the error."""
    if entry.outputs:
        more = len(entry.outputs) - 1 + entry.outputs_dropped
        name = safe_text(entry.outputs[0].path.name)
        return name if more == 0 else f"{name} (+{more} more)"
    if entry.error is not None:
        return _cut(safe_text(entry.error), _SUMMARY_CHARS)
    return "-"


def _took(entry: HistoryEntry) -> str:
    return ADDED if entry.origin == "added" else duration_text(entry.duration_s)


def entry_line(entry: HistoryEntry) -> str:
    return (
        f"{entry.id[:SHORT_ID_CHARS]}  {_when(entry.started)}  {entry.outcome:<9}  "
        f"{entry.command:<11}  {_took(entry):>10}  {_summary(entry)}"
    )


def list_lines(shown: Sequence[HistoryEntry], total: int) -> list[str]:
    """The heading and one line per entry; `total` is how many the History holds."""
    if total == 0:
        return [EMPTY]
    if not shown:
        return [NOTHING_FOUND]
    noun = "entry" if total == 1 else "entries"
    count = f"{total} {noun}" if len(shown) == total else f"{len(shown)} of {total} {noun}"
    return [f"{count}, newest first (ID, started, outcome, command, time taken, file written):"] + [
        entry_line(entry) for entry in shown
    ]


def journal_warnings(journal: Journal) -> list[str]:
    """What to tell about the lines of the History file that were not used."""
    lines = []
    if journal.skipped:
        lines.append(
            f"warning: {_plural(journal.skipped, 'line')} of the History file could not be read "
            "(damaged, or cut short when a run was stopped) and were skipped; the other entries "
            "are shown"
        )
    if journal.newer:
        was = "was" if journal.newer == 1 else "were"
        lines.append(
            f"warning: {_plural(journal.newer, 'line')} {was} written by a newer version of "
            "Anima Merger Studio and are not shown; update the app to see them"
        )
    return lines


def _source_lines(entry: HistoryEntry) -> list[str]:
    if not entry.sources:
        return ["Models read: none named in the command line"]
    lines = ["Models read:"]
    for source in entry.sources:
        digest = "not known" if source.sha256 is None else source.sha256
        lines.append(f"  {safe_text(str(source.path))}  SHA-256 {digest}")
    return lines


def _output_lines(entry: HistoryEntry) -> list[str]:
    if not entry.outputs and not entry.outputs_dropped:
        return ["Written: nothing"]
    lines = ["Written:"]
    lines += [f"  {safe_text(str(f.path))} ({format_size(f.size)})" for f in entry.outputs]
    if entry.outputs_dropped:
        lines.append(
            f"  {entry.outputs_dropped} more files were written and are not listed (too many, "
            "or names with control or invisible characters)"
        )
    return lines


def show_lines(entry: HistoryEntry) -> list[str]:
    """Everything about one entry."""
    if entry.origin == "added":
        when = [line.format(when=_when(entry.started, seconds=True)) for line in ADDED_LINES]
        command_line = "none (added from a file)"
    else:
        when = [
            f"Started: {_when(entry.started, seconds=True)}, took "
            f"{duration_text(entry.duration_s)}",
            f"Outcome: {entry.outcome} (exit code {entry.exit_code})",
        ]
        command_line = equivalent_command(entry.args)
    lines = [f"Entry: {entry.id}", f"Command: {entry.command}", *when]
    if entry.error is not None:
        lines.append(f"Error: {safe_text(entry.error)}")
    lines += [
        f"Folder: {safe_text(str(entry.cwd))}",
        f"Command line: {command_line}",
        *_source_lines(entry),
        *_output_lines(entry),
        f"App version: {safe_text(entry.app_version)}",
    ]
    return lines


def add_lines(outcomes: Sequence[AddOutcome]) -> tuple[list[str], list[str]]:
    """What `history add` prints: the files added or already there, and the files refused."""
    done: list[str] = []
    refused: list[str] = []
    for outcome in outcomes:
        path = safe_text(str(outcome.path))
        if outcome.status == "added" and outcome.entry is not None:
            done.append(f"Added: {path} ({outcome.entry.command})")
        elif outcome.status == "already":
            done.append(f"Already in the History: {path}")
        else:
            refused.append(NOT_ADDED.format(reason=safe_text(outcome.text)))
    return done, refused
