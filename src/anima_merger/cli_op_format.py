"""Text shared by the operation commands, built as plain strings (no printing, no I/O).

Everything that comes from a file or from the user goes through `safe_text` first.
"""

from collections.abc import Iterable
from pathlib import Path

from anima_merger.cli_format import format_size, safe_text
from anima_merger.core.safety_types import Finding, Reliability

RELIABILITY_LABELS = {
    Reliability.CERTAIN: "certo",
    Reliability.PROBABLE: "probabile",
    Reliability.TO_VERIFY: "da verificare su Anima",
}
CSV_DIGITS = 6  # significant digits of the numbers of a CSV table
RELIABILITY_OF_METHOD = "Reliability of the method (the math, not how the images will look)"


def warning_lines(warnings: Iterable[str]) -> list[str]:
    """One `warning: ...` line for each text."""
    return [f"warning: {safe_text(text)}" for text in warnings]


def written_line(path: Path, size: int | None, label: str = "Written") -> str:
    """`Written: path (56.0 MB)` (with another `label`, for example `CSV written`); the size is
    `-` when it is not known."""
    return f"{label}: {safe_text(str(path))} ({format_size(size)})"


def space_line(subject: str, needed: int, free: int, folder: Path, *, exact: bool = True) -> str:
    """The disk space the `subject` (for example `merged LoRA`) needs in `folder` against the free
    one; `exact` is False when the size is the largest the rank rule can give."""
    how = "about" if exact else "at most about"
    return (
        f"Disk space: the {subject} needs {how} {format_size(needed)}; "
        f"{format_size(free)} free in {safe_text(str(folder))}"
    )


def csv_number(value: float | None) -> str:
    """A number of a CSV table with 6 significant digits (`0.00623412`), empty when not known."""
    return "" if value is None else repr(float(f"{value:.{CSV_DIGITS}g}"))


def finding_text(finding: Finding) -> str:
    """The message of a finding with its reliability label, safe to show."""
    return f"{safe_text(finding.message)} (reliability: {RELIABILITY_LABELS[finding.reliability]})"
