"""The legend and the table of the epochs in the text of `compat --epochs`.

An epoch is named by a label: its epoch number when every epoch has one and they are all
different, else its position (`#1` is the first in the order used). File names are long, so the
legend gives them once and the table shows the label only. Numbers that are not defined are `-`;
the cosines have four decimals so that 0.996 and 1.000 can be told apart, and a cosine that is
below 1 but would still print as 1.0000 is shown as `>0.9999` (`<-0.9999` for the negative one).
File names are shown in quotes (`quoted`), so that a name is visibly the name and never a line of
the report.
"""

from collections.abc import Sequence

from anima_merger.cli_compat_table import table
from anima_merger.cli_format import safe_text
from anima_merger.core.compat_epochs_types import EpochRow, EpochsReport

_NONE = "-"
_NEARLY_ONE = 0.99995  # a cosine at or above this (and below 1) would print as 1.0000
_BELOW_ONE = ">0.9999"
_ABOVE_MINUS_ONE = "<-0.9999"
_HEADER = ("epoch", "steps", "norm", "growth", "movement", "cos prev", "cos final", "strength")
_EXPLANATION = (
    "  growth: the change of the norm from the previous epoch (unit in the header); movement: "
    "how much the update changed since the previous epoch, as a share of its size",
    "  cos prev, cos final: the cosine of the update with the previous and with the final epoch "
    "(1.0000 is the same direction; >0.9999 is just below it)",
    "  strength: the strength at which the final epoch has the size of this epoch, only when "
    "this epoch points the same way as the final one",
)
_BASE_EXPLANATION = (
    "  vs base: the norm of the update over the norm of the base weights it changes (a plain "
    "number, with no light)"
)


def quoted(name: str) -> str:
    """A file name as it is shown in a line of the report: escaped, in single quotes, and with
    the quote itself written `\\x27`, so that nothing in a name can end the quotes."""
    return "'" + safe_text(name).replace("'", "\\x27") + "'"


def labels_are_numbers(report: EpochsReport) -> bool:
    """True when every epoch has its own epoch number."""
    numbers = [row.epoch for row in report.epochs]
    return None not in numbers and len(set(numbers)) == len(numbers)


def epoch_labels(report: EpochsReport) -> tuple[str, ...]:
    """The label of each epoch, in order."""
    if labels_are_numbers(report):
        return tuple(str(row.epoch) for row in report.epochs)
    return tuple(f"#{row.position + 1}" for row in report.epochs)


def legend_lines(report: EpochsReport) -> list[str]:
    """Label -> file name, one line per epoch."""
    what = "epoch number" if labels_are_numbers(report) else "position in the order used"
    return [
        f"Files ({what} -> file name):",
        *(
            f"  {label} -> {quoted(row.name)}"
            for label, row in zip(epoch_labels(report), report.epochs, strict=True)
        ),
    ]


def _format(value: float | None, spec: str) -> str:
    return _NONE if value is None else format(value, spec)


def _cosine(value: float | None) -> str:
    """A cosine with four decimals; one that rounds to +-1.0000 without being +-1 says so."""
    if value is None:
        return _NONE
    if _NEARLY_ONE <= value < 1.0:
        return _BELOW_ONE
    if -1.0 < value <= -_NEARLY_ONE:
        return _ABOVE_MINUS_ONE
    return format(value, ".4f")


def _row(label: str, row: EpochRow, *, base: bool) -> tuple[str, ...]:
    cells = (
        label,
        _NONE if row.steps is None else str(row.steps),
        f"{row.norm:.4g}",
        _format(row.growth, "+.1%"),
        _format(row.movement, ".1%"),
        _cosine(row.cosine_previous),
        _cosine(row.cosine_final),
        _format(row.strength_equivalent_final, ".2f"),
    )
    return (*cells, _format(row.relative_to_base, ".2%")) if base else cells


def table_lines(report: EpochsReport) -> list[str]:
    """The table of the epochs, with `vs base` only when a base was given."""
    header: Sequence[str] = (*_HEADER, "vs base") if report.base_given else _HEADER
    rows = [
        _row(label, row, base=report.base_given)
        for label, row in zip(epoch_labels(report), report.epochs, strict=True)
    ]
    explanation = (*_EXPLANATION, _BASE_EXPLANATION) if report.base_given else _EXPLANATION
    return ["Epochs:", *table([tuple(header), *rows]), *explanation]
