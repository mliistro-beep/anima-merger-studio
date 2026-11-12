"""Views of the heatmap data: the cells of `WeightMeasures` added up per block and per component.

Pure functions of the result, no torch, for the command line and the GUI. Like the block map, the
shares are over the energy of the whole DiT, extra cells (llm_adapter, x_embedder, final_layer)
included in that total; the views themselves cover the main blocks only, so their shares add up
to 1 minus the share of the extra cells.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import get_args

from anima_merger.core.arch import Component
from anima_merger.core.lora_analysis_types import WeightMeasures

_COMPONENTS: tuple[str, ...] = get_args(Component)  # the layout order of a block


@dataclass(frozen=True)
class EnergyShare:
    """The energy of a block or a component, its norm and its share of the DiT energy."""

    energy: float
    norm: float
    share: float


def _share(weights: WeightMeasures, energy: float) -> EnergyShare:
    total = weights.dit_energy
    return EnergyShare(energy, math.sqrt(energy), energy / total if total > 0.0 else 0.0)


def by_block(weights: WeightMeasures) -> tuple[EnergyShare, ...]:
    """One entry per block (index = block), components added; a block without modules is 0.

    ValueError for a cell past `weights.block_count` (a result that was not built by the analysis).
    """
    parts: list[list[float]] = [[] for _ in range(weights.block_count)]
    for cell in weights.cells:
        if cell.block is None:
            continue
        if cell.block >= weights.block_count:
            raise ValueError(
                f"a cell is in block {cell.block}, past the last block ({weights.block_count - 1})"
            )
        parts[cell.block].append(cell.energy)
    return tuple(_share(weights, math.fsum(values)) for values in parts)


def by_component(weights: WeightMeasures) -> Mapping[str, EnergyShare]:
    """One entry per component in layout order (self_attn, cross_attn, mlp, adaln), blocks added."""
    return MappingProxyType(
        {
            component: _share(
                weights, math.fsum(c.energy for c in weights.cells if c.component == component)
            )
            for component in _COMPONENTS
        }
    )
