"""The detail of one History entry, with what is still on disk.

`detail_of` looks at the file system (which files are still there, the folder to open, the
picture to show), so the page calls it off the window's thread. The History never checks the
content of a file: a file with the same name may have been replaced since. Every text from the
journal goes through `safe_text`; the command line to copy is given only when it is safe to
paste into a terminal (`copyable_command`).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.cli_format import format_size, safe_text
from anima_merger.cli_history_format import duration_text
from anima_merger.history.model import HistoryEntry
from anima_merger.i18n import t, tn
from anima_merger.jobs.spec import copyable_command, equivalent_command
from anima_merger.viewmodel.history_resume import GridResume, grid_resume, load_target
from anima_merger.viewmodel.history_table import outcome_name

PICTURE_SUFFIX: Final = ".png"


@dataclass(frozen=True)
class FileLine:
    """A file of the entry: its path, its size when written (None: not known) and whether a
    file of that name is there now."""

    path: Path
    size: int | None
    present: bool


@dataclass(frozen=True)
class HistoryDetail:
    entry: HistoryEntry
    outputs: tuple[FileLine, ...]
    sources: tuple[FileLine, ...]
    folder: Path | None  # the folder to open, None when none of them is there now
    picture: Path | None  # the first PNG written that is still there
    command: str  # the command line to show
    copyable: str | None  # the command line to copy, None when it is not safe to paste
    load: Path | None = None  # the model to load into the page of the operation, or None
    resume: GridResume | str | None = None  # the run to queue again, why not, or None


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:  # a path the system refuses (too long, a dead disk): not there
        return False


def _is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _folder(entry: HistoryEntry) -> Path | None:
    for output in entry.outputs:
        if _is_dir(output.path.parent):
            return output.path.parent
    return entry.cwd if _is_dir(entry.cwd) else None


def detail_of(entry: HistoryEntry) -> HistoryDetail:
    """The detail of `entry`, looking at the disk now (slow on a dead disk: off the window)."""
    outputs = tuple(FileLine(f.path, f.size, _is_file(f.path)) for f in entry.outputs)
    sources = tuple(FileLine(s.path, None, _is_file(s.path)) for s in entry.sources)
    picture = next(
        (f.path for f in outputs if f.present and f.path.suffix.lower() == PICTURE_SUFFIX), None
    )
    return HistoryDetail(
        entry=entry,
        outputs=outputs,
        sources=sources,
        folder=_folder(entry),
        picture=picture,
        command=equivalent_command(entry.args),
        # an entry added from a file has no command line that would make the file again
        copyable=None if entry.origin == "added" else copyable_command(entry.args),
        load=load_target(entry),
        resume=grid_resume(entry),
    )


def _gone(line: FileLine) -> str:
    return "" if line.present else " " + t("(not there any more)")


def _output_lines(detail: HistoryDetail) -> list[str]:
    dropped = detail.entry.outputs_dropped
    if not detail.outputs and not dropped:
        return [t("Written: nothing")]
    lines = [t("Written:")]
    lines += [
        f"  {safe_text(str(f.path))} ({format_size(f.size)}){_gone(f)}" for f in detail.outputs
    ]
    if dropped:
        lines.append(
            "  "
            + tn(
                "{count} more file was written and is not listed (too many, or a name with "
                "control or invisible characters).",
                "{count} more files were written and are not listed (too many, or names with "
                "control or invisible characters).",
                dropped,
            )
        )
    return lines


def _source_lines(detail: HistoryDetail, digests: Sequence[str | None]) -> list[str]:
    if not detail.sources:
        return [t("Models read: none named in the command line")]
    lines = [t("Models read:")]
    for line, digest in zip(detail.sources, digests, strict=True):
        shown = t("SHA-256 not known") if digest is None else f"SHA-256 {digest}"
        lines.append(f"  {safe_text(str(line.path))}  {shown}{_gone(line)}")
    return lines


def _run_lines(entry: HistoryEntry, started: str) -> list[str]:
    """When it ran and how it ended; for an entry added from a file, that no command ran."""
    if entry.origin == "added":
        return [
            t(
                "Added to the History from the file, dated {when}: no command ran, so the time "
                "is the one of the file and the duration is not known.",
                when=started,
            )
        ]
    return [
        t("Started: {when}, took {took}", when=started, took=duration_text(entry.duration_s)),
        t(
            "Outcome: {outcome} (exit code {code})",
            outcome=outcome_name(entry.outcome),
            code=entry.exit_code,
        ),
    ]


def detail_lines(detail: HistoryDetail) -> tuple[str, ...]:
    """Everything about the entry, one line each, in the language of the app."""
    entry = detail.entry
    started = entry.started.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    lines = [t("Command: {command}", command=entry.command), *_run_lines(entry, started)]
    if entry.error is not None:
        lines.append(t("Error: {error}", error=safe_text(entry.error)))
    command_line = t("none (added from a file)") if entry.origin == "added" else detail.command
    lines += [
        t("Folder: {folder}", folder=safe_text(str(entry.cwd))),
        t("Command line: {line}", line=command_line),
        *_source_lines(detail, [source.sha256 for source in entry.sources]),
        *_output_lines(detail),
        t("Entry {id}, app version {version}", id=entry.id, version=safe_text(entry.app_version)),
    ]
    return tuple(lines)
