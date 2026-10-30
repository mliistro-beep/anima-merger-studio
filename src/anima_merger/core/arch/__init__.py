"""Architecture profiles: recognize an Anima checkpoint and describe its structure."""

from anima_merger.core.arch.detect import detect_anima
from anima_merger.core.arch.errors import (
    ArchitectureError,
    IncompleteModel,
    InconsistentShapes,
    LoraNotCheckpoint,
    MixedPrefixes,
    NotAnimaModel,
    UnsupportedGeneration,
)
from anima_merger.core.arch.layout import Component, TensorSpec
from anima_merger.core.arch.lora_names import (
    KOHYA_TE_PREFIX,
    KOHYA_UNET_PREFIX,
    PEFT_DIT_PREFIX,
    LoraPart,
    LoraTarget,
    build_lora_targets,
    kohya_module_name,
)
from anima_merger.core.arch.model import (
    MARKER_KEY,
    PREFIXES,
    AnimaModel,
    KeyInfo,
    add_prefix,
    strip_prefix,
)
from anima_merger.core.arch.profile import (
    GENERATIONS,
    SEMANTIC_CONNECTOR,
    ArchProfile,
    GenerationSpec,
    OpaqueGroup,
    VariantSpec,
    build_profile,
)
from anima_merger.core.arch.text_encoder import (
    QWEN3_0_6B,
    TE_SIZE_NAMES,
    TextEncoderProfile,
    TextEncoderSpec,
    build_text_encoder_profile,
)

__all__ = [
    "GENERATIONS",
    "KOHYA_TE_PREFIX",
    "KOHYA_UNET_PREFIX",
    "MARKER_KEY",
    "PEFT_DIT_PREFIX",
    "QWEN3_0_6B",
    "SEMANTIC_CONNECTOR",
    "TE_SIZE_NAMES",
    "PREFIXES",
    "AnimaModel",
    "ArchProfile",
    "ArchitectureError",
    "Component",
    "GenerationSpec",
    "IncompleteModel",
    "InconsistentShapes",
    "KeyInfo",
    "LoraPart",
    "LoraTarget",
    "LoraNotCheckpoint",
    "MixedPrefixes",
    "NotAnimaModel",
    "OpaqueGroup",
    "TensorSpec",
    "TextEncoderProfile",
    "TextEncoderSpec",
    "UnsupportedGeneration",
    "VariantSpec",
    "add_prefix",
    "build_lora_targets",
    "build_profile",
    "build_text_encoder_profile",
    "detect_anima",
    "kohya_module_name",
    "strip_prefix",
]
