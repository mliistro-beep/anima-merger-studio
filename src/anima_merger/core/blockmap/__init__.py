"""The block map of a LoRA: where the weight update concentrates, per block and component.

Pure core (no Qt). Reads the tensors of LoRA files one module at a time; see model.py for what
the numbers mean.
"""

from anima_merger.core.blockmap.compute import lora_block_map
from anima_merger.core.blockmap.errors import BlockMapError, InvalidFactors
from anima_merger.core.blockmap.model import (
    COMPONENTS,
    Cell,
    CellKey,
    EnergySummary,
    LoraBlockMap,
)
from anima_merger.core.blockmap.norms import delta_energy
from anima_merger.core.blockmap.result import (
    BlockMapResult,
    MapFn,
    SkippedFile,
    SkipReason,
)
from anima_merger.core.blockmap.run import block_map_paths

__all__ = [
    "COMPONENTS",
    "BlockMapError",
    "BlockMapResult",
    "Cell",
    "CellKey",
    "EnergySummary",
    "InvalidFactors",
    "LoraBlockMap",
    "MapFn",
    "SkipReason",
    "SkippedFile",
    "block_map_paths",
    "delta_energy",
    "lora_block_map",
]
