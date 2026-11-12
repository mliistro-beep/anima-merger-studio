"""Plain LoRA files (kohya and PEFT formats) read against the architecture profiles.

The DiT part is read against the Anima profile, the text encoder part (`lora_te_*`, kohya only)
against the profile of its Qwen3 0.6B text encoder.

The conversion between the two formats is `core.lora_format.convert`. It is not imported here on
purpose: it needs torch, and this package (so `core.inspect` and the CLI) must stay free of it.
"""

from anima_merger.core.lora_format.errors import (
    IncompleteLoraModule,
    InvalidLoraAlpha,
    LoraBlockOutOfRange,
    LoraFormatError,
    LoraKeyMismatch,
    LoraNotConvertible,
    LoraShapeMismatch,
    MixedLoraFormats,
    UnsupportedLoraType,
)
from anima_merger.core.lora_format.identify import (
    BeyondSupportedLora,
    IdentifiedLora,
    LoraIdentity,
    NotAnimaLora,
    RejectedLora,
    identify_lora,
)
from anima_merger.core.lora_format.model import AlphaSource, LoraFileFormat, LoraModule, ParsedLora
from anima_merger.core.lora_format.parse import parse_lora
from anima_merger.core.lora_format.recognize import (
    KOHYA_DIT_START,
    KOHYA_TE_START,
    count_anima_modules,
)
from anima_merger.core.lora_format.shapes import MAX_LORA_RANK

__all__ = [
    "KOHYA_DIT_START",
    "KOHYA_TE_START",
    "MAX_LORA_RANK",
    "AlphaSource",
    "BeyondSupportedLora",
    "IdentifiedLora",
    "IncompleteLoraModule",
    "InvalidLoraAlpha",
    "LoraBlockOutOfRange",
    "LoraFileFormat",
    "LoraFormatError",
    "LoraIdentity",
    "LoraKeyMismatch",
    "LoraNotConvertible",
    "LoraModule",
    "LoraShapeMismatch",
    "MixedLoraFormats",
    "NotAnimaLora",
    "ParsedLora",
    "RejectedLora",
    "UnsupportedLoraType",
    "count_anima_modules",
    "identify_lora",
    "parse_lora",
]
