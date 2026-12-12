"""What the safety checks return: findings, a report, and the error for a report with errors.

A check is a pure function of headers already read. It never raises for an expected
combination: it returns findings. Messages are in English, say what is wrong and what to do.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from anima_merger.core.arch import AnimaModel
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import SafetensorsHeader


class Level(StrEnum):
    ERROR = "error"  # the operation must not start
    WARNING = "warning"  # the operation can start; the user is told


class Reliability(StrEnum):
    """How sure the claim of a finding is (the labels of the app)."""

    CERTAIN = "certain"
    PROBABLE = "probable"
    TO_VERIFY = "to_verify"  # to verify on Anima


class Code(StrEnum):
    """Stable identifiers of the findings: tests and the UI match on them, not on the text."""

    SHAPES_DIFFER = "shapes_differ"
    LORA_GENERATION_TOO_LARGE = "lora_generation_too_large"
    LORA_SIZES_MISMATCH = "lora_sizes_mismatch"
    OUTPUT_DROPS_KEYS = "output_drops_keys"
    GENERATIONS_DIFFER = "generations_differ"
    LARGER_MODEL_NOT_A = "larger_model_not_a"
    LORA_WILL_BE_REMAPPED = "lora_will_be_remapped"
    LORA_WITHOUT_ADALN = "lora_without_adaln"
    LORA_HAS_TEXT_ENCODER = "lora_has_text_encoder"
    SAME_FILE_TWICE = "same_file_twice"
    ALPHA_METADATA_DISAGREES = "alpha_metadata_disagrees"
    DIM_METADATA_DISAGREES = "dim_metadata_disagrees"
    CONNECTOR_MISMATCH = "connector_mismatch"
    TURBO = "turbo"
    TURBO_MIXED = "turbo_mixed"
    TURBO_DERIVED = "turbo_derived"
    TURBO_LORA = "turbo_lora"
    LEFTOVER_PARTIALS = "leftover_partials"
    RECORDED_NAME_DIFFERS = "recorded_name_differs"
    WEIGHTS_OUT_OF_RANGE = "weights_out_of_range"
    DESTINATION_REFUSED = "destination_refused"
    LORA_UNVERIFIED_MODULES = "lora_unverified_modules"
    LORA_GENERATION_NOTE = "lora_generation_note"
    MERGE_TEXT_ENCODER_UNVERIFIED = "merge_text_encoder_unverified"
    EXTRACT_UNMATCHED_TENSORS = "extract_unmatched_tensors"
    EXTRACT_MIXED_TYPES = "extract_mixed_types"
    EXTRACT_SAME_FILE = "extract_same_file"
    COMPAT_SAME_TRIGGER = "compat_same_trigger"
    COMPAT_ADALN_SEVERAL = "compat_adaln_several"
    COMPAT_MODULE_PROBLEM = "compat_module_problem"
    COMPAT_TEXT_ENCODER = "compat_text_encoder"
    COMPAT_SAME_TRAINING = "compat_same_training"
    EPOCHS_ORDER_GIVEN = "epochs_order_given"
    EPOCHS_DIFFERENT_SESSION = "epochs_different_session"
    EPOCHS_MODULE_PROBLEM = "epochs_module_problem"
    EPOCHS_FILE_PROBLEM = "epochs_file_problem"
    EPOCHS_STEPS_NOT_RISING = "epochs_steps_not_rising"
    EPOCHS_DIFFERENT_NAMES = "epochs_different_names"
    FIX_MOSTLY_ERASED = "fix_mostly_erased"
    FIX_BLOCKS_LOW = "fix_blocks_low"
    FIX_OVERLAP_MAY_MOVE = "fix_overlap_may_move"
    FIX_OVERLAP_REMOVED = "fix_overlap_removed"
    FIX_OVERLAP_LOWER = "fix_overlap_lower"
    FIX_BLOCKS_LIMITED = "fix_blocks_limited"
    FIX_SAME_INITIALISATION = "fix_same_initialisation"
    FIX_NOTHING_CHANGED = "fix_nothing_changed"
    FIX_ROUNDING = "fix_rounding"
    FIX_PRECISION_LOSS = "fix_precision_loss"
    FIX_COPIED_ONLY_FIXED = "fix_copied_only_fixed"
    FIX_COPIED_TEXT_ENCODER = "fix_copied_text_encoder"
    FIX_COPIED_OUTSIDE_BLOCKS = "fix_copied_outside_blocks"
    FIX_COPIED_NO_UPDATE = "fix_copied_no_update"
    FIX_MODULE_PROBLEM = "fix_module_problem"
    FIX_METADATA = "fix_metadata"
    # The findings of a finished job that used to be plain text (M4.10b3).
    PRECISION_ALREADY_FP8 = "precision_already_fp8"
    PRECISION_FP8_LOSS = "precision_fp8_loss"
    PRECISION_ZEROED = "precision_zeroed"
    PRECISION_KEPT_TYPE = "precision_kept_type"
    BAKE_ROUNDING_LOSS = "bake_rounding_loss"
    MERGE_NEW_BLOCKS_FROM_SOURCE = "merge_new_blocks_from_source"
    MERGE_GIVES_A = "merge_gives_a"
    MERGE_GIVES_B = "merge_gives_b"
    CONVERT_ALPHA_FOLDED = "convert_alpha_folded"
    REMAP_STAMP_UNREADABLE = "remap_stamp_unreadable"
    REMAP_SOURCE_ASSUMED = "remap_source_assumed"
    REMAP_SOURCE_FROM_STAMP = "remap_source_from_stamp"
    REMAP_STAMP_DISAGREES = "remap_stamp_disagrees"
    REMAP_FIRST_SOURCE_ASSUMED = "remap_first_source_assumed"
    REMAP_NO_BLOCKS = "remap_no_blocks"
    REMAP_LOOKS_SMALLER = "remap_looks_smaller"
    LORA_ENERGY_LOST = "lora_energy_lost"
    RESIZE_SMALL_MODULES = "resize_small_modules"
    EXTRACT_ENERGY_LOST = "extract_energy_lost"
    EXTRACT_IDENTICAL_MODULES = "extract_identical_modules"
    METADATA_ENTRIES_SKIPPED = "metadata_entries_skipped"
    METADATA_KEYS_LEFT_OUT = "metadata_keys_left_out"
    METADATA_TAGS_TOO_LONG = "metadata_tags_too_long"
    METADATA_TAGS_UNREADABLE = "metadata_tags_unreadable"


@dataclass(frozen=True)
class Finding:
    """One thing a check found: what is wrong plus what to do, and how sure the claim is."""

    level: Level
    code: Code
    message: str
    reliability: Reliability


def error(code: Code, message: str, reliability: Reliability = Reliability.CERTAIN) -> Finding:
    return Finding(Level.ERROR, code, message, reliability)


def warning(code: Code, message: str, reliability: Reliability = Reliability.CERTAIN) -> Finding:
    return Finding(Level.WARNING, code, message, reliability)


def messages(findings: Iterable[Finding]) -> tuple[str, ...]:
    """The messages of `findings`, in order: the text the CLI prints for each."""
    return tuple(finding.message for finding in findings)


class SafetyCheckFailed(AnimaMergerError):
    """A report had errors: the message holds all of them, one per line."""

    def __init__(self, messages: tuple[str, ...]) -> None:
        super().__init__("\n".join(messages))
        self.messages = messages


@dataclass(frozen=True)
class SafetyReport:
    """The findings of one or more checks, in the order they were found."""

    findings: tuple[Finding, ...] = ()

    @property
    def errors(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.level is Level.ERROR)

    @property
    def warnings(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.level is Level.WARNING)

    @property
    def has_errors(self) -> bool:
        return any(f.level is Level.ERROR for f in self.findings)

    def raise_if_errors(self) -> None:
        """Raise SafetyCheckFailed with every error message; warnings never raise."""
        if self.has_errors:
            raise SafetyCheckFailed(tuple(f.message for f in self.errors))

    @classmethod
    def combine(cls, *reports: "SafetyReport") -> "SafetyReport":
        return cls(tuple(f for report in reports for f in report.findings))


@dataclass(frozen=True)
class LoadedCheckpoint:
    """A recognized checkpoint and its header: the model says what it is, the header its shapes
    and metadata. Both come from one read of the file; no tensor data is needed."""

    model: AnimaModel
    header: SafetensorsHeader
