"""Plain LoRA files (kohya and PEFT formats) read against the architecture profiles.

The DiT part is read against the Anima profile, the text encoder part (`lora_te_*`, kohya only)
against the profile of its Qwen3 0.6B text encoder.
"""

from anima_merger.core.lora_format.errors import (
    IncompleteLoraModule,
    InvalidLoraAlpha,
    LoraBlockOutOfRange,
    LoraFormatError,
    LoraKeyMismatch,
    LoraShapeMismatch,
    MixedLoraFormats,
    UnsupportedLoraType,
)
from anima_merger.core.lora_format.model import AlphaSource, LoraFileFormat, LoraModule, ParsedLora
from anima_merger.core.lora_format.parse import parse_lora
from anima_merger.core.lora_format.recognize import count_anima_modules

__all__ = [
    "AlphaSource",
    "IncompleteLoraModule",
    "InvalidLoraAlpha",
    "LoraBlockOutOfRange",
    "LoraFileFormat",
    "LoraFormatError",
    "LoraKeyMismatch",
    "LoraModule",
    "LoraShapeMismatch",
    "MixedLoraFormats",
    "ParsedLora",
    "UnsupportedLoraType",
    "count_anima_modules",
    "parse_lora",
]
