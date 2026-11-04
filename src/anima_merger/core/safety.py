"""Safety checks before an operation starts: pure functions of headers already read.

The checks return a `SafetyReport` and never raise for an expected combination; the caller
shows the warnings and calls `raise_if_errors()`. The reports of several checks are joined with
`SafetyReport.combine`. The types live in safety_types.py and the checks in safety_checkpoints.py
(checkpoints), safety_turbo.py (Turbo), safety_lora.py (a LoRA on a checkpoint) and
safety_output.py (what an output must keep, merge weights); this module is the one place to
import them from.
"""

from anima_merger.core.safety_checkpoints import check_checkpoints, check_distinct_files
from anima_merger.core.safety_lora import check_lora_on_checkpoint
from anima_merger.core.safety_output import check_merge_weights, check_output_complete
from anima_merger.core.safety_types import (
    Code,
    Finding,
    Level,
    LoadedCheckpoint,
    Reliability,
    SafetyCheckFailed,
    SafetyReport,
)

__all__ = [
    "Code",
    "Finding",
    "Level",
    "LoadedCheckpoint",
    "Reliability",
    "SafetyCheckFailed",
    "SafetyReport",
    "check_checkpoints",
    "check_distinct_files",
    "check_lora_on_checkpoint",
    "check_merge_weights",
    "check_output_complete",
]
