"""What the trash question of the Library says about files that served to make files of this app
(no Qt).

The History is read off the window's thread before the question (it may hold many entries); a
History that cannot be read is said, and the files can be moved all the same. Only a warning:
the files go to the trash of the system, from where they can be put back.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.core.errors import AnimaMergerError
from anima_merger.history.dependents import SourceUse, uses_of
from anima_merger.i18n import t, tn
from anima_merger.library.named_files import KnownFile
from anima_merger.viewmodel.history_state import read_history

MAX_NAMES = 5  # names said in a row (files, and the files each one made); the rest are counted


@dataclass(frozen=True)
class SourcesRead:
    """The files that served as a source, and why the History could not be read ("" when it
    could)."""

    uses: tuple[SourceUse, ...]
    problem: str


def read_uses(settings_path: Path, files: Sequence[KnownFile]) -> SourcesRead:
    """The uses of `files` in the History of the settings at `settings_path`."""
    try:
        state = read_history(settings_path)  # newest first
    except (AnimaMergerError, OSError) as exc:
        return SourcesRead((), safe_text(str(exc)))
    return SourcesRead(uses_of(reversed(state.entries), files), "")


def _names(paths: Sequence[Path]) -> str:
    shown = ", ".join(path.name for path in paths[:MAX_NAMES])
    more = len(paths) - MAX_NAMES
    return shown if more <= 0 else t("{names} and {count} more", names=shown, count=more)


def _line(use: SourceUse) -> str:
    parts = []
    if use.made:
        parts.append(t("used to make {names}", names=_names(use.made)))
    if use.gone:
        parts.append(
            tn(
                "used by {count} operation whose files are no longer there",
                "used by {count} operations whose files are no longer there",
                use.gone,
            )
        )
    sure = (
        t("(certo)")
        if use.reliability == "certo"
        else t("(probabile: matched by the path only, another file may have taken it)")
    )
    return f"- {use.path.name}: {'; '.join(parts)} {sure}"


def uses_lines(read: SourcesRead) -> tuple[str, ...]:
    """The lines to add to the trash question; none when no file served as a source."""
    if read.problem:
        return (
            t(
                "The History could not be read ({reason}), so it is not known whether these "
                "files were used to make files of this app.",
                reason=read.problem,
            ),
        )
    if not read.uses:
        return ()
    lines = [t("Some of these files were used to make files of this app (from the History):")]
    lines.extend(_line(use) for use in read.uses[:MAX_NAMES])
    more = len(read.uses) - MAX_NAMES
    if more > 0:
        lines.append(tn("- and {count} more file", "- and {count} more files", more))
    lines.append(
        t(
            "The History keeps their recipes, but Load into the page and Resume will not find "
            "these files until you put them back from the trash."
        )
    )
    return tuple(lines)
