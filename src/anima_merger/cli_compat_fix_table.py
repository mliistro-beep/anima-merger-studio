"""The before / after table of `compat-fix`: the total, each block and each component.

Plain strings only. Columns: the cosine of the pair, the overlap of the output directions above
chance (the number `compat` judges) and the share of the fixed LoRA that remains, each as
`before -> after`. A block or component where neither LoRA has an update is not listed.
"""

from anima_merger.cli_compat_table import number, table
from anima_merger.cli_format import percent, safe_text
from anima_merger.core.compat_fix_types import FixCell, LoraFixReport

_HEADER = ("", "modules", "cosine", "overlap", "remains")
_NONE = "n/a"


def _remaining(cell: FixCell) -> str:
    return _NONE if cell.remaining is None else percent(cell.remaining)


def _cosine(value: float | None) -> str:
    """The cosine with a sign and three decimals; a value that rounds to zero is `+0.000`, never
    `-0.000` (a cosine of -1e-9 is zero for every use)."""
    text = number(value, "+.3f")
    return "+0.000" if text == "-0.000" else text


def _row(scope: str, cell: FixCell) -> tuple[str, ...]:
    before, after = cell.before, cell.after
    return (
        scope,
        str(before.modules),
        f"{_cosine(before.cosine)} -> {_cosine(after.cosine)}",
        f"{number(before.overlap_adjusted, '.2f')} -> {number(after.overlap_adjusted, '.2f')}",
        _remaining(cell),
    )


def _has_update(cell: FixCell) -> bool:
    return cell.before.modules > 0 or cell.energy_before > 0.0


def table_lines(report: LoraFixReport) -> list[str]:
    """The table with a legend; the rows of the blocks and components with something to show."""
    rows = [_HEADER, _row("total", report.total)]
    rows += [
        _row(f"block {item.block}", item.cell) for item in report.by_block if _has_update(item.cell)
    ]
    rows += [
        _row(safe_text(item.component), item.cell)
        for item in report.by_component
        if _has_update(item.cell)
    ]
    return [
        "Before and after the fix (the pair measured as 'anima-merger compat' does, both LoRAs "
        "at strength 1; after is measured on the written numbers):",
        *table(rows),
        "  cosine: the part of the two updates that points the same way (0 is none); overlap: "
        "how much of the output directions of the weaker LoRA lie inside those of the other, "
        "above chance (what compat judges); remains: the share of the fixed LoRA that is left "
        "(the squared size of its update after over before)",
    ]
