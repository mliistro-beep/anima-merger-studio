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
from anima_merger.core.arch.layout import TensorSpec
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

__all__ = [
    "GENERATIONS",
    "MARKER_KEY",
    "SEMANTIC_CONNECTOR",
    "PREFIXES",
    "AnimaModel",
    "ArchProfile",
    "ArchitectureError",
    "GenerationSpec",
    "IncompleteModel",
    "InconsistentShapes",
    "KeyInfo",
    "LoraNotCheckpoint",
    "MixedPrefixes",
    "NotAnimaModel",
    "OpaqueGroup",
    "TensorSpec",
    "UnsupportedGeneration",
    "VariantSpec",
    "add_prefix",
    "build_profile",
    "detect_anima",
    "strip_prefix",
]
