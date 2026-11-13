"""The CSV table of `compat --epochs`: one row per epoch and scope.

Scopes: `total` (the whole DiT: every column), `block` (one row per main block: `norm` and
`share`) and `component` (`norm`). `position` is the 1-based position of the epoch in the order
used and `epoch` its epoch number, empty when the file has none. The rows of an epoch come
together, the epochs in order. Numbers have 6 significant digits and an empty cell when they are
not defined; the names of files and components are text cells made safe against spreadsheet
formulas (`csv_text_cell`).
"""

from anima_merger.cli_op_format import csv_number
from anima_merger.core.compat_epochs_types import EpochRow, EpochsReport
from anima_merger.core.escape import csv_text_cell

EPOCHS_COLUMNS: tuple[str, ...] = (
    "position",
    "file",
    "epoch",
    "steps",
    "scope",
    "block",
    "component",
    "norm",
    "share",
    "growth",
    "growth_unit",
    "movement",
    "cosine_previous",
    "cosine_final",
    "strength_equivalent_final",
    "relative_to_base",
)
_EMPTY_TAIL = [""] * 7  # share is filled apart: growth ... relative_to_base


def _who(row: EpochRow) -> list[str]:
    return [
        str(row.position + 1),
        csv_text_cell(row.name),
        "" if row.epoch is None else str(row.epoch),
        "" if row.steps is None else str(row.steps),
    ]


def _total(row: EpochRow) -> list[str]:
    return [
        *_who(row),
        "total",
        "",
        "",
        csv_number(row.norm),
        "",
        csv_number(row.growth),
        row.growth_unit or "",
        csv_number(row.movement),
        csv_number(row.cosine_previous),
        csv_number(row.cosine_final),
        csv_number(row.strength_equivalent_final),
        csv_number(row.relative_to_base),
    ]


def _part(
    row: EpochRow, scope: str, block: str, component: str, norm: float, share: str
) -> list[str]:
    return [
        *_who(row),
        scope,
        block,
        csv_text_cell(component),
        csv_number(norm),
        share,
        *_EMPTY_TAIL,
    ]


def epochs_rows(report: EpochsReport) -> list[list[str]]:
    """The rows of the CSV table, in the order of `EPOCHS_COLUMNS`."""
    rows = []
    for row in report.epochs:
        k = row.position
        rows.append(_total(row))
        rows += [
            _part(row, "block", str(b.block), "", b.norms[k], csv_number(b.shares[k]))
            for b in report.blocks
        ]
        rows += [
            _part(row, "component", "", c.component, c.norms[k], "") for c in report.components
        ]
    return rows
