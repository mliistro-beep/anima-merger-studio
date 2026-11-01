"""What a block map is: the energy of the update of a LoRA, per block and component.

For each LoRA module the energy is ||dW||_F^2 with dW = scale * up @ down, the update at strength
1 (the absolute size of the LoRA, not relative to any checkpoint). A cell is a place of the DiT:
a (block, component) pair of the main blocks, or an "extra" cell for the modules outside them
(x_embedder, t_embedder, llm_adapter, final_layer; one cell per group). The energy of a cell is
the sum of its modules, its norm is the square root of that, and its share is its energy over
the energy of the whole DiT, so the shares of all cells sum to 1. The text encoder part of a LoRA
is not in the shares: it only has a norm of its own, 0.0 when the file has no such part.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import get_args

from anima_merger.core.arch import Component
from anima_merger.core.blockmap.errors import BlockMapError
from anima_merger.core.lora_format import LoraFileFormat

COMPONENTS: tuple[Component, ...] = get_args(Component)  # layout order of a block
_SHARE_TOLERANCE = 1e-9


def _check_energy(value: float, what: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise BlockMapError(
            f"the energy of {what} must be a finite number of 0 or more, not {value}. "
            "This is a bug of the program: please report it"
        )


@dataclass(frozen=True)
class CellKey:
    """Where a cell is: a block and a component, or (extra cells) a group outside the blocks."""

    block: int | None = None
    component: Component | None = None
    group: str | None = None

    def __post_init__(self) -> None:
        main = self.block is not None and self.component is not None and self.group is None
        extra = bool(self.group) and self.block is None and self.component is None
        if not (main or extra) or (self.block is not None and self.block < 0):
            raise BlockMapError(
                "a cell needs either a block (0 or more) with a component, or a group name "
                f"alone, not {self}. This is a bug of the program: please report it"
            )

    @classmethod
    def main(cls, block: int, component: Component) -> "CellKey":
        return cls(block=block, component=component)

    @classmethod
    def of_group(cls, group: str) -> "CellKey":
        return cls(group=group)

    @property
    def is_extra(self) -> bool:
        return self.group is not None

    @property
    def label(self) -> str:
        return f"block {self.block} {self.component}" if self.group is None else self.group


@dataclass(frozen=True)
class Cell:
    """One cell: how many modules it has, their summed energy and its share of the DiT."""

    key: CellKey
    modules: int
    energy: float
    share: float

    def __post_init__(self) -> None:
        _check_energy(self.energy, self.key.label)

    @property
    def norm(self) -> float:
        return math.sqrt(self.energy)


@dataclass(frozen=True)
class EnergySummary:
    """The energy and the share of a block or of a component (cells added together)."""

    energy: float
    share: float

    @property
    def norm(self) -> float:
        return math.sqrt(self.energy)


@dataclass(frozen=True)
class LoraBlockMap:
    """The block map of one LoRA file. Build it with `from_energies` (computes the shares)."""

    path: Path
    file_format: LoraFileFormat
    block_count: int
    cells: Mapping[CellKey, Cell]  # read-only, in layout order
    text_encoder_modules: int
    text_encoder_energy: float  # 0.0 when the LoRA has no text encoder part
    rank_min: int  # over all modules, text encoder included
    rank_max: int  # the same: the whole file; see dit_rank_max and grouping_rank
    epoch: int | None = None  # ss_epoch of the metadata; None when absent or not a whole number
    dit_rank_max: int | None = None  # largest rank of the DiT modules; None: no DiT modules

    def __post_init__(self) -> None:
        if not 1 <= self.rank_min <= self.rank_max:
            raise BlockMapError(
                f"the ranks must satisfy 1 <= rank_min <= rank_max, not {self.rank_min} and "
                f"{self.rank_max}. This is a bug of the program: please report it"
            )
        if self.dit_rank_max is not None and not 1 <= self.dit_rank_max <= self.rank_max:
            raise BlockMapError(
                f"dit_rank_max must satisfy 1 <= dit_rank_max <= rank_max, not "
                f"{self.dit_rank_max} and {self.rank_max}. "
                "This is a bug of the program: please report it"
            )
        if self.epoch is not None and self.epoch < 0:
            raise BlockMapError(f"the epoch must be 0 or more, not {self.epoch}")
        if self.block_count < 1:
            raise BlockMapError(f"a block count must be 1 or more, not {self.block_count}")
        _check_energy(self.text_encoder_energy, "the text encoder")
        cells = MappingProxyType(dict(self.cells))
        object.__setattr__(self, "cells", cells)
        for key, cell in cells.items():
            if key != cell.key:
                raise BlockMapError(f"the cell {cell.key.label} is stored under the key {key}")
            if key.block is not None and key.block >= self.block_count:
                raise BlockMapError(f"{key.label} is past the last block ({self.block_count - 1})")
        total = self.dit_energy
        for cell in cells.values():
            expected = cell.energy / total if total > 0 else 0.0
            if not math.isclose(cell.share, expected, rel_tol=0.0, abs_tol=_SHARE_TOLERANCE):
                raise BlockMapError(
                    f"the share of {cell.key.label} is {cell.share}, not {expected}"
                )

    @classmethod
    def from_energies(
        cls,
        path: Path,
        file_format: LoraFileFormat,
        block_count: int,
        energies: Mapping[CellKey, tuple[int, float]],
        *,
        text_encoder_modules: int,
        text_encoder_energy: float,
        rank_min: int,
        rank_max: int,
        epoch: int | None = None,
        dit_rank_max: int | None = None,
    ) -> "LoraBlockMap":
        """A map from (module count, energy) per cell; the shares are worked out here."""
        for key, (_, energy) in energies.items():
            _check_energy(energy, key.label)
        total = math.fsum(energy for _, energy in energies.values())
        cells = {
            key: Cell(key, modules, energy, energy / total if total > 0 else 0.0)
            for key, (modules, energy) in energies.items()
        }
        return cls(
            path,
            file_format,
            block_count,
            cells,
            text_encoder_modules,
            text_encoder_energy,
            rank_min,
            rank_max,
            epoch,
            dit_rank_max,
        )

    @property
    def grouping_rank(self) -> int:
        """The rank the `rank` group uses: the largest of the DiT modules, so a large text
        encoder rank does not move a LoRA to another group. A file with no DiT modules has no
        DiT rank, and the largest rank of the file stands in (such a file is never grouped)."""
        return self.rank_max if self.dit_rank_max is None else self.dit_rank_max

    @property
    def dit_energy(self) -> float:
        return math.fsum(cell.energy for cell in self.cells.values())

    @property
    def dit_norm(self) -> float:
        return math.sqrt(self.dit_energy)

    @property
    def text_encoder_norm(self) -> float:
        return math.sqrt(self.text_encoder_energy)

    @property
    def is_null(self) -> bool:
        """True when the DiT update is exactly zero: every share is 0, there is nothing to map."""
        return self.dit_energy == 0.0

    @property
    def has_adaln(self) -> bool:
        """True when the LoRA has adaLN modulation modules in its blocks."""
        return any(key.component == "adaln" for key in self.cells)

    @property
    def has_extra_modules(self) -> bool:
        """True when it has modules outside the main blocks (embedders, adapter, final layer)."""
        return any(key.is_extra for key in self.cells)

    @property
    def has_text_encoder(self) -> bool:
        return self.text_encoder_modules > 0

    @property
    def extra_share(self) -> float:
        """The share of the modules outside the main blocks (in neither view below)."""
        return math.fsum(c.share for k, c in self.cells.items() if k.is_extra)

    def _summary(self, energy: float) -> EnergySummary:
        total = self.dit_energy
        return EnergySummary(energy, energy / total if total > 0 else 0.0)

    def by_block(self) -> tuple[EnergySummary, ...]:
        """One summary per block (index = block), components added; blocks without modules are 0.

        Extra cells are not in any block: see `extra_share`.
        """
        sums = [0.0] * self.block_count
        parts: list[list[float]] = [[] for _ in sums]
        for key, cell in self.cells.items():
            if key.block is not None:
                parts[key.block].append(cell.energy)
        for index, energies in enumerate(parts):
            sums[index] = math.fsum(energies)
        return tuple(self._summary(energy) for energy in sums)

    def by_component(self) -> Mapping[Component, EnergySummary]:
        """One summary per component in layout order, blocks added (extra cells not included)."""
        return MappingProxyType(
            {
                component: self._summary(
                    math.fsum(c.energy for k, c in self.cells.items() if k.component == component)
                )
                for component in COMPONENTS
            }
        )
