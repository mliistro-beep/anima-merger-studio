"""Anima generations as data, and the profile built from one of them.

A generation is a row of `GENERATIONS` (keyed by the number of main blocks, which is read from the
file): its name, its label for messages, whether this version can work with it, and the tensors
it has on top of the common layout (layout.py). Adding a generation is adding a row, and setting
`supported` once its profile has been verified against real files; the engine (detect.py) does
not change. All three known generations (28, 40 and 52 blocks) are supported; `supported=False`
stays available for a row that is recognized but not usable yet, and for tests that inject a
table with such a row.

A generation may also know optional variants: the same layout plus one or more opaque groups
(for example the Semantic Connector of Anima-3.8B v1.1). An opaque group is a whole subtree of
keys recognized by its prefix: it is accepted whatever keys and shapes it holds, classified as
kind "opaque", always preserved, and never merged, blended or remapped. Its keys are not listed
in the profile; the file is the only source of truth for them.

`ArchProfile` is the prefix-free description of one generation: every canonical key with its
classification, the order of the groups for the block sliders, and the groups an output must
never drop. It also holds the LoRA target table (lora_names.py), built from the
`kind == "linear"` entries: module path -> target and kohya name -> target.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

from anima_merger.core.arch.layout import (
    ADAPTER_BLOCK,
    ADAPTER_BLOCKS,
    FIXED_TENSORS,
    MAIN_BLOCK,
    POS_EMBEDDER_TENSORS,
    SIZE_NAMES,
    TensorSpec,
)
from anima_merger.core.arch.lora_names import LoraTarget, build_lora_targets

# The groups of the common layout that a merge must keep: ComfyUI recognizes Anima from the
# llm_adapter keys. Groups of `extra_tensors` (RoPE buffers...) are preserved as well.
ALWAYS_PRESERVED = ("llm_adapter",)
_HEAD_GROUPS = ("x_embedder", "t_embedder", "llm_adapter")
_TAIL_GROUPS = ("final_layer",)


@dataclass(frozen=True)
class OpaqueGroup:
    """A subtree of keys kept verbatim: preserved, never merged or remapped."""

    name: str  # group name given to its keys, e.g. "anima_v2_connector"
    key_prefix: str  # canonical-key prefix of the subtree, with the trailing dot


@dataclass(frozen=True)
class VariantSpec:
    """An optional extension of a generation, recognized by the presence of its opaque groups."""

    name: str  # e.g. "semantic-connector"
    label: str  # how messages call it
    requirements: str  # what else the user needs to use it, for messages
    opaque_groups: tuple[OpaqueGroup, ...]


SEMANTIC_CONNECTOR = VariantSpec(
    name="semantic-connector",
    label="Semantic Connector (Anima-3.8B v1.1)",
    requirements=(
        "it also needs the separate Qwen3.5 4B text encoder and dedicated ComfyUI/Forge nodes"
    ),
    opaque_groups=(OpaqueGroup("anima_v2_connector", "anima_v2_connector."),),
)


@dataclass(frozen=True)
class GenerationSpec:
    """One row of the table of generations."""

    name: str  # profile name, e.g. "anima-2b"
    blocks: int  # number of main blocks
    label: str  # how messages call it, e.g. "Anima-2.9B"
    supported: bool  # False: recognized (specific error) but no profile is usable yet
    extra_tensors: tuple[TensorSpec, ...] = ()  # beyond the common layout; copied, not blended
    variants: tuple[VariantSpec, ...] = ()  # optional extensions (opaque groups)


GENERATIONS: Mapping[int, GenerationSpec] = MappingProxyType(
    {
        28: GenerationSpec("anima-2b", 28, "Anima 2B", True),
        40: GenerationSpec("anima-2.9b", 40, "Anima-2.9B", True, POS_EMBEDDER_TENSORS),
        52: GenerationSpec(
            "anima-3.8b", 52, "Anima-3.8B", True, POS_EMBEDDER_TENSORS, (SEMANTIC_CONNECTOR,)
        ),
    }
)


def lora_generation() -> GenerationSpec:
    """The generation LoRA files are first read against: the smallest one this version supports.

    This stays the 28-block generation (the smallest) on purpose. `inspect` reads a LoRA with it
    first and moves to a larger generation only when the LoRA has a block past it; the block
    map (blockmap) only covers LoRAs of this generation, because shares over different block
    counts cannot be compared directly.
    """
    return min((g for g in GENERATIONS.values() if g.supported), key=lambda g: g.blocks)


def find_variant(name: str) -> VariantSpec | None:
    """The variant of the table of generations with this name, else None."""
    return next(
        (v for g in GENERATIONS.values() for v in g.variants if v.name == name),
        None,
    )


def generation_containing_block(index: int) -> GenerationSpec | None:
    """The smallest known generation that has a main block with this index, else None."""
    return min(
        (g for g in GENERATIONS.values() if index < g.blocks), key=lambda g: g.blocks, default=None
    )


@dataclass(frozen=True, eq=False)
class ArchProfile:
    """What an Anima generation looks like, without any key prefix.

    Compared and hashed by identity (`eq=False`): the `tensors` field is a read-only mapping,
    which has no value hash, and `build_profile` returns one shared object per generation.
    """

    generation: GenerationSpec
    tensors: Mapping[str, TensorSpec]  # canonical key -> spec
    block_order: tuple[str, ...]  # groups in slider order
    preserved_groups: tuple[str, ...]  # groups an output must never drop
    lora_targets: Mapping[str, LoraTarget]  # module path -> target
    lora_by_kohya: Mapping[str, LoraTarget]  # kohya name -> target
    variant: VariantSpec | None = None  # the variant this file has, if any
    opaque_groups: tuple[OpaqueGroup, ...] = ()  # subtrees kept verbatim (from the variant)

    @property
    def name(self) -> str:
        return self.generation.name

    @property
    def block_count(self) -> int:
        return self.generation.blocks

    @property
    def size_names(self) -> Mapping[str, str]:
        """Plain words for each named size (C, T, A...), for messages."""
        return SIZE_NAMES

    def derive_sizes(self, shapes: Mapping[str, tuple[int, ...]]) -> dict[str, int]:
        """The named sizes (C, T, A...) of a file, read from the tensors that define them.

        `shapes` maps canonical keys to shapes and must have the rank of the layout. The first
        tensor in layout order that defines a symbol wins.
        """
        sizes: dict[str, int] = {}
        for key, spec in self.tensors.items():
            for symbol, size in zip(spec.defines, shapes[key], strict=False):
                if symbol is not None:
                    sizes.setdefault(symbol, size)
        return sizes

    def size_sources(self) -> dict[str, str]:
        """For each named size, the canonical key of the tensor that `derive_sizes` read it from."""
        sources: dict[str, str] = {}
        for key, spec in self.tensors.items():
            for symbol in spec.defines:
                if symbol is not None:
                    sources.setdefault(symbol, key)
        return sources

    def expected_shape(self, key: str, sizes: Mapping[str, int]) -> tuple[int, ...]:
        """Shape of a canonical key given the sizes of the file."""
        return self.tensors[key].expected_shape(sizes)


@cache
def build_profile(generation: GenerationSpec, variant: VariantSpec | None = None) -> ArchProfile:
    """The profile of a generation, with one of its variants if given (cached: immutable)."""
    opaque = () if variant is None else variant.opaque_groups
    specs: list[TensorSpec] = []
    for index in range(generation.blocks):
        specs += [t.at(index, main_block=True) for t in MAIN_BLOCK]
    for index in range(ADAPTER_BLOCKS):
        specs += [t.at(index, main_block=False) for t in ADAPTER_BLOCK]
    specs += FIXED_TENSORS
    specs += generation.extra_tensors
    extra_groups = tuple(dict.fromkeys(t.group for t in generation.extra_tensors))
    blocks = tuple(f"blocks.{index}" for index in range(generation.blocks))
    tensors = MappingProxyType({spec.path: spec for spec in specs})
    lora_targets, lora_by_kohya = build_lora_targets(tensors)
    return ArchProfile(
        generation=generation,
        tensors=tensors,
        block_order=_HEAD_GROUPS + blocks + _TAIL_GROUPS,
        preserved_groups=ALWAYS_PRESERVED + extra_groups + tuple(g.name for g in opaque),
        variant=variant,
        opaque_groups=opaque,
        lora_targets=lora_targets,
        lora_by_kohya=lora_by_kohya,
    )
