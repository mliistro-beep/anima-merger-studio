"""The block map of a LoRA: where the weight update concentrates, per block and component.

Pure core (no Qt). Reads the tensors of LoRA files one module at a time; see model.py for what
the numbers mean.
"""

from anima_merger.core.blockmap.compute import lora_block_map
from anima_merger.core.blockmap.csv_out import (
    protected_files,
    write_file_table,
    write_group_table,
    write_skipped_table,
)
from anima_merger.core.blockmap.errors import BlockMapError, InvalidFactors
from anima_merger.core.blockmap.groups import (
    UNLABELED,
    GroupsReport,
    GroupStats,
    Stats,
    group_maps,
    group_typed,
)
from anima_merger.core.blockmap.hashing import HashError, hash_files, sha256_of_file
from anima_merger.core.blockmap.info_out import info_document, write_info
from anima_merger.core.blockmap.labels import (
    LabelRow,
    LabelsError,
    LabelUsage,
    LoraLabels,
    label_for,
    label_usage,
    read_labels,
)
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
    "UNLABELED",
    "BlockMapError",
    "BlockMapResult",
    "Cell",
    "CellKey",
    "EnergySummary",
    "GroupStats",
    "GroupsReport",
    "HashError",
    "InvalidFactors",
    "LabelRow",
    "LabelUsage",
    "LabelsError",
    "LoraBlockMap",
    "LoraLabels",
    "MapFn",
    "SkipReason",
    "SkippedFile",
    "Stats",
    "block_map_paths",
    "delta_energy",
    "group_maps",
    "group_typed",
    "hash_files",
    "info_document",
    "label_for",
    "label_usage",
    "lora_block_map",
    "protected_files",
    "read_labels",
    "sha256_of_file",
    "write_file_table",
    "write_group_table",
    "write_info",
    "write_skipped_table",
]
