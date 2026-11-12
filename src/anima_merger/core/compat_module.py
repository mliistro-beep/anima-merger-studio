"""What the measures of one module of the compatibility check are: plain frozen data, no torch.

A module is measured once, with every LoRA that has an update there (a weight that is not 0, a
scale that is not 0, an energy above 0). `energies` are the squared norms of the updates with the
strength and block weight applied; `pairs` hold, for each pair of those LoRAs, the inner product
of the two updates and the overlap of their output directions. `sum_energy` is the squared norm
of the sum of all the updates and `base_energy` that of the checkpoint tensor (None without a
base). The totals of the report are sums of these records.
"""

from collections.abc import Mapping
from dataclasses import dataclass

PartName = str  # "dit" or "text_encoder"


@dataclass(frozen=True)
class ModuleInfo:
    """Where a module sits."""

    module: str
    part: PartName
    block: int | None  # main blocks only
    component: str | None  # main blocks only
    group: str | None  # outside the main blocks, and "text_encoder"
    kv: bool  # cross_attn k_proj or v_proj: the modules that read the prompt

    @property
    def cell(self) -> tuple[int | None, str]:
        """(block, component) of a main-block module, (None, group) of the others."""
        if self.block is not None and self.component is not None:
            return self.block, self.component
        return None, self.group or ""

    @property
    def adaln(self) -> bool:
        return self.component == "adaln"


@dataclass(frozen=True)
class PairModule:
    """The pair (a, b) in one module. `weight` is the weaker of the two energies."""

    dot: float
    overlap: float | None
    chance: float | None
    weight: float


@dataclass(frozen=True)
class ModuleMeasure:
    """One module, measured; see the module text."""

    info: ModuleInfo
    energies: Mapping[int, float]
    pairs: Mapping[tuple[int, int], PairModule]
    sum_energy: float
    base_energy: float | None
