"""Generator of tiny synthetic Anima files (checkpoints and LoRAs) with the real key layout."""

from tests.synthetic.dims import REAL_DIMS, TINY_DIMS, SyntheticDims
from tests.synthetic.layout import (
    ANIMA_2_9B,
    ANIMA_2B,
    ANIMA_3_8B,
    DEFAULT_RANK,
    PREFIX_AESTHETIC,
    PREFIX_BASE,
    Layout,
    LoraFormat,
    LoraModule,
    ModuleSet,
    checkpoint_layout,
    kohya_module_name,
    lora_layout,
    lora_modules,
)
from tests.synthetic.values import Dtype, ValueMode, encode_scalar, encode_values
from tests.synthetic.writers import write_checkpoint, write_lora

__all__ = [
    "ANIMA_2B",
    "ANIMA_2_9B",
    "ANIMA_3_8B",
    "DEFAULT_RANK",
    "PREFIX_AESTHETIC",
    "PREFIX_BASE",
    "REAL_DIMS",
    "TINY_DIMS",
    "Dtype",
    "Layout",
    "LoraFormat",
    "LoraModule",
    "ModuleSet",
    "SyntheticDims",
    "ValueMode",
    "checkpoint_layout",
    "encode_scalar",
    "encode_values",
    "kohya_module_name",
    "lora_layout",
    "lora_modules",
    "write_checkpoint",
    "write_lora",
]
