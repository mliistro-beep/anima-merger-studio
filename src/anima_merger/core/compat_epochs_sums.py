"""From the measured modules to sums per epoch, per block and per component (no torch).

Sums use `math.fsum`. Every figure is over the DiT modules; the text encoder modules are only
summed apart (`energy_per_epoch`). A block row holds, for every epoch, the norm of the block and
its share of the total energy of that epoch. A block that has no energy in the first epoch has no
growth ratio (it would be infinite) and is left out of `top_growing`; a block that goes from no
energy (or almost none) to a real share is named by `concentrated_growth`
(`core.compat_epochs_signals`), which does not use a ratio for it.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from anima_merger.core.compat_aggregate import COMPONENT_ORDER
from anima_merger.core.compat_epochs_run import EpochModule
from anima_merger.core.compat_epochs_thresholds import TOP_GROWING_BLOCKS
from anima_merger.core.compat_epochs_types import EpochBlockRow, EpochComponentRow, GrowingBlock


@dataclass(frozen=True)
class Sums:
    """Sums over some modules, per epoch: energy, inner product with the previous epoch and
    inner product with the final epoch."""

    energy: tuple[float, ...]
    previous: tuple[float, ...]
    final: tuple[float, ...]


def sum_modules(modules: Sequence[EpochModule], count: int) -> Sums:
    """The sums of the energy and of the two inner products, per epoch, over `modules`."""
    return Sums(
        energy_per_epoch(modules, count),
        tuple(math.fsum(m.dot_previous[k] for m in modules) for k in range(count)),
        tuple(math.fsum(m.dot_final[k] for m in modules) for k in range(count)),
    )


def energy_per_epoch(modules: Sequence[EpochModule], count: int) -> tuple[float, ...]:
    """The energy (squared norm) of each epoch summed over `modules`."""
    return tuple(math.fsum(m.energies[k] for m in modules) for k in range(count))


def block_rows(
    modules: Sequence[EpochModule], count: int, blocks: int
) -> tuple[EpochBlockRow, ...]:
    """One row per block of the target generation."""
    total = energy_per_epoch(modules, count)
    rows = []
    for block in range(blocks):
        energy = energy_per_epoch([m for m in modules if m.info.block == block], count)
        shares = tuple(e / t if t > 0.0 else 0.0 for e, t in zip(energy, total, strict=True))
        rows.append(EpochBlockRow(block, tuple(math.sqrt(e) for e in energy), shares))
    return tuple(rows)


def component_rows(modules: Sequence[EpochModule], count: int) -> tuple[EpochComponentRow, ...]:
    """The four components of the main blocks, then each group outside them that has modules."""
    names = list(COMPONENT_ORDER)
    for m in modules:
        name = m.info.cell[1]
        if m.info.block is None and name not in names:
            names.append(name)
    return tuple(
        EpochComponentRow(
            name,
            tuple(
                math.sqrt(e)
                for e in energy_per_epoch([m for m in modules if m.info.cell[1] == name], count)
            ),
        )
        for name in names
    )


def top_growing(blocks: Sequence[EpochBlockRow]) -> tuple[GrowingBlock, ...]:
    """The blocks whose norm grew most from the first to the last epoch (ratio above 1)."""
    grown = [
        GrowingBlock(row.block, row.norms[-1] / row.norms[0], row.norms[0], row.norms[-1])
        for row in blocks
        if row.norms[0] > 0.0 and row.norms[-1] > row.norms[0]
    ]
    grown.sort(key=lambda g: (-g.ratio, g.block))
    return tuple(grown[:TOP_GROWING_BLOCKS])


def relative_to_base(modules: Sequence[EpochModule], count: int) -> tuple[float | None, ...]:
    """Per epoch: the norm of the update over the norm of the base weights it changes, on the
    modules whose base tensor was read; None without any."""
    with_base = [m for m in modules if m.base_energy is not None]
    base = math.fsum(m.base_energy or 0.0 for m in with_base)
    if base <= 0.0:
        return (None,) * count
    return tuple(math.sqrt(e / base) for e in energy_per_epoch(with_base, count))
