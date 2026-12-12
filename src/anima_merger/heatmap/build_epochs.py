"""The map of `compat --epochs`: the share of the energy of the update in each block, one row per
epoch, from the `EpochsReport` the comparison already computed.

Each row is an epoch, labelled as in the report (its epoch number, or #N, its position in the
order used, when the files have no usable epoch numbers): a block that takes a larger share in the
later rows is where the training concentrated, which is what the "concentrated growth" signal
measures. The shares are a percentage of the energy of the whole transformer of that epoch, so
every row splits 100 over the blocks; the scale is open (0 to the largest share), for the same
reason as the map of a LoRA. certo as numbers; whether a growing share means overcooking is not
known.
"""

from anima_merger.core.compat_epochs_types import EpochsReport
from anima_merger.heatmap.build_common import check_block, finite_values, non_finite_notes, set_once
from anima_merger.heatmap.errors import NothingToMap
from anima_merger.heatmap.model import Heatmap, HeatRow, Mode, Reading
from anima_merger.i18n import N_, t

_PERCENT = 100.0
_READING = N_(
    "a block whose share grows in the later epochs is where the training concentrated; whether "
    "that is overcooking is not known"
)
_NO_BLOCKS = N_(
    "no block of the transformer was measured in the epochs, so there is no share to draw"
)


def epoch_labels(report: EpochsReport) -> tuple[str, ...]:
    """The label of each epoch: its epoch number when every epoch has its own, else #N (the
    position in the order used), the same labels as the text report."""
    numbers = [row.epoch for row in report.epochs]
    if None not in numbers and len(set(numbers)) == len(numbers):
        return tuple(str(number) for number in numbers)
    return tuple(f"#{row.position + 1}" for row in report.epochs)


def heatmap_from_epochs(report: EpochsReport) -> Heatmap:
    """The share of the energy per block of every epoch of `report`."""
    blocks = report.target_blocks
    if not report.blocks:
        raise NothingToMap(t(_NO_BLOCKS))
    count = len(report.epochs)
    shares: list[dict[int, float]] = [{} for _ in range(count)]
    for row in report.blocks:
        check_block(row.block, blocks, t("a block of the epochs"))
        for position, share in enumerate(row.shares[:count]):
            where = t("block {block} of epoch {position}", block=row.block, position=position + 1)
            set_once(shares[position], row.block, _PERCENT * share, where)
    rows: list[HeatRow] = []
    skipped = 0
    for label, values in zip(epoch_labels(report), shares, strict=True):
        found, lost = finite_values(values.get(n) for n in range(blocks))
        rows.append(HeatRow(t("epoch {label}", label=label), found))
        skipped += lost
    return Heatmap(
        title=t("Share of the energy per block, epoch by epoch"),
        unit=t("% of the energy of the whole transformer of each epoch"),
        mode=Mode.SINGLE,
        blocks=blocks,
        rows=tuple(rows),
        reliability="certo",
        reading=Reading(t(_READING), "da verificare su Anima"),
        notes=non_finite_notes(skipped),
    )
