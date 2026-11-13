"""The blocks and the components in the text of `compat --epochs`.

One line per block, always every block: a bar of the norm in the last epoch (the same `#` bar as
the weights map of `analyze`), the share of the energy in the first and in the last epoch, the
ratio of the norm of the block between the last and the first epoch (`-` when the first is zero)
and a `*` on the blocks a signal names.
"""

from anima_merger.cli_analyze_lora_weights import bar
from anima_merger.cli_compat_table import table
from anima_merger.core.compat_epochs_types import EpochsReport

_MARK = "*"
_NONE = "-"
_LEGEND = (
    f"  {_MARK} marks a block named by a signal (see Signals). share is the part of the "
    "update's energy that is in the block; ratio is the norm of the block in the last epoch "
    "over its norm in the first one (- when the first is zero)"
)


def _ratio(first: float, last: float) -> str:
    return _NONE if first == 0.0 else f"{last / first:.2f}x"


def block_lines(report: EpochsReport) -> list[str]:
    """The map of the blocks, its legend and the blocks that grew most."""
    strongest = max((block.norms[-1] for block in report.blocks), default=0.0)
    marked = {block for signal in report.signals for block in signal.blocks}
    rows = [("block", "bar", "share first -> last", "ratio", "")]
    for block in report.blocks:
        rows.append(
            (
                str(block.block),
                bar(block.norms[-1], strongest),
                f"{block.shares[0]:.1%} -> {block.shares[-1]:.1%}",
                _ratio(block.norms[0], block.norms[-1]),
                _MARK if block.block in marked else "",
            )
        )
    lines = ["Blocks (bar: the norm of the block in the last epoch):", *table(rows), _LEGEND]
    if report.top_growing:
        top = ", ".join(f"{item.block} ({item.ratio:.2f}x)" for item in report.top_growing)
        lines.append(f"  Grew most from the first to the last epoch: {top}")
    return lines


def component_lines(report: EpochsReport) -> list[str]:
    """The norm of each component in the first and in the last epoch."""
    rows = [("component", "first", "last", "ratio")]
    rows += [
        (
            item.component,
            f"{item.norms[0]:.4g}",
            f"{item.norms[-1]:.4g}",
            _ratio(item.norms[0], item.norms[-1]),
        )
        for item in report.components
    ]
    return ["Components (norm of the update in the first and in the last epoch):", *table(rows)]
