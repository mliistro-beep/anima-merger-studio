"""What a run over files returns: the maps, and the files that have none with the reason why."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from anima_merger.core.blockmap.model import LoraBlockMap
from anima_merger.core.inspect import FileKind


class SkipReason(StrEnum):
    UNREADABLE = "unreadable"  # not a safetensors file, or it could not be read
    NOT_A_LORA = "not_a_lora"  # an Anima checkpoint or the text encoder
    NOT_ANIMA = "not_anima"  # another model, or a LoRA for one
    UNSUPPORTED_GENERATION = (
        "unsupported_generation"  # a LoRA of 40 or 52 blocks (not mapped), or past every generation
    )
    LORA_REJECTED = "lora_rejected"  # LoHa, LoKr, mixed formats, incomplete modules...
    DAMAGED = "damaged"  # a tensor is NaN, missing, too large, or the file changed


_BY_KIND = {
    FileKind.UNREADABLE: SkipReason.UNREADABLE,
    FileKind.CHECKPOINT: SkipReason.NOT_A_LORA,
    FileKind.CHECKPOINT_REJECTED: SkipReason.NOT_A_LORA,
    FileKind.TEXT_ENCODER: SkipReason.NOT_A_LORA,
    FileKind.NOT_ANIMA: SkipReason.NOT_ANIMA,
    FileKind.UNSUPPORTED_GENERATION: SkipReason.UNSUPPORTED_GENERATION,
    FileKind.LORA_REJECTED: SkipReason.LORA_REJECTED,
    FileKind.LORA: SkipReason.DAMAGED,  # parsed once, then not: the file changed meanwhile
}


def reason_for_kind(kind: FileKind) -> SkipReason:
    """The skip reason for what the inspector found a file to be."""
    return _BY_KIND[kind]


@dataclass(frozen=True)
class SkippedFile:
    path: Path  # absolute, links not resolved
    reason: SkipReason
    message: str  # says what is wrong and what to do


MapFn = Callable[[LoraBlockMap], None]  # called with each map as soon as it is made


@dataclass(frozen=True)
class BlockMapResult:
    """Maps and skipped files in path order, plus what the scan left out (as InspectResult)."""

    maps: tuple[LoraBlockMap, ...]
    skipped: tuple[SkippedFile, ...]
    skipped_links: tuple[Path, ...]
    ignored: tuple[Path, ...]
    unreadable_folders: tuple[Path, ...]
