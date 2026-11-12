"""Small helpers shared by the sections of the text of `compat`."""

from collections.abc import Sequence

from anima_merger.core.compat_types import PairResult


def number(value: float | None, fmt: str) -> str:
    return "n/a" if value is None else format(value, fmt)


def table(rows: Sequence[Sequence[str]], *, indent: str = "  ") -> list[str]:
    """Rows of cells as aligned columns separated by two spaces."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))] if rows else []
    return [
        indent
        + "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    ]


def pair_label(pair: PairResult) -> str:
    return f"{pair.a + 1} + {pair.b + 1}"
