"""Text shared by the operation commands, built as plain strings (no printing, no I/O).

Everything that comes from a file or from the user goes through `safe_text` first.
"""

from collections.abc import Iterable
from pathlib import Path

from anima_merger.cli_format import format_size, safe_text

RELIABILITY_OF_METHOD = "Reliability of the method (the math, not how the images will look)"


def warning_lines(warnings: Iterable[str]) -> list[str]:
    """One `warning: ...` line for each text."""
    return [f"warning: {safe_text(text)}" for text in warnings]


def written_line(path: Path, size: int | None) -> str:
    """`Written: path (56.0 MB)`; the size is `-` when it is not known."""
    return f"Written: {safe_text(str(path))} ({format_size(size)})"
