"""LoraSource: a parsed LoRA with the strength and block weights it is applied with.

It also records which generation of Anima the LoRA was made for, because a LoRA of a smaller
generation parsed against a larger profile maps its blocks onto other layers without any error.
The generation is found like the `remap` command does (remap_lora_source.py): the generation
given by the caller, else the remap stamp of the file, else the smallest generation that holds
the blocks of the file (a guess, flagged in `origin.assumed`).

A LoRA of a smaller generation can be read against a larger checkpoint only through
`LoraSource.remapped`, which moves its blocks in memory with the manifests of the `remap`
command and leaves a `MemoryRemap` marker. The index (lora_delta_index.py) accepts a source
made for fewer blocks than the checkpoint only with a marker whose modules are exactly the
original ones moved by the manifest. The marker cannot be used to bypass the generation check;
it is a consistency check of the objects, not a proof: nothing ties it to the bytes of the file
beyond the shape checks the index makes on every module.
"""

import math
from dataclasses import dataclass

from anima_merger.core.arch import (
    ArchProfile,
    generation_containing_block,
    lora_generation,
    manifest_between,
)
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_delta_errors import (
    InvalidDeltaValue,
    LoraFileMismatch,
    LoraGenerationMismatch,
)
from anima_merger.core.lora_format import ParsedLora
from anima_merger.core.messages import message
from anima_merger.core.remap_lora_names import retarget_lora
from anima_merger.core.remap_lora_source import SourceChoice, resolve_source_from_floor
from anima_merger.core.remap_stamp import read_stamp
from anima_merger.core.weights import BlockWeights


def _blocks_floor(parsed: ParsedLora) -> int:
    """The block count of the smallest generation that holds the blocks of the modules."""
    blocks = [m.target.block for m in parsed.modules if m.target.block is not None]
    spec = generation_containing_block(max(blocks)) if blocks else None
    return (spec or lora_generation()).blocks


@dataclass(frozen=True)
class MemoryRemap:
    """The marker of a source whose blocks were moved in memory to a larger generation.

    `original` is the LoRA as the file reads (the modules of the generation it was made for);
    the source's `parsed` must be exactly `original` moved from `from_blocks` to `to_blocks`,
    which the index checks. It says how the modules were made; it is not tied to the file bytes.
    """

    original: ParsedLora
    from_blocks: int
    to_blocks: int


@dataclass(frozen=True)
class LoraSource:
    """A parsed LoRA with its header (for the tensor shapes), strength and block weights.

    `origin.blocks` is the generation the LoRA was made for. `mapped_blocks` is the block count
    of the profile its modules were parsed against, which must be the checkpoint's. They are the
    same unless `remap` is set (see `remapped`): then `origin` keeps the original generation
    while the modules are read against the larger one.
    """

    header: SafetensorsHeader
    parsed: ParsedLora
    strength: float  # the user's LoRA strength; may be negative
    weights: BlockWeights
    origin: SourceChoice
    mapped_blocks: int
    remap: MemoryRemap | None = None

    def __post_init__(self) -> None:
        if self.header.path != self.parsed.path:
            raise LoraFileMismatch(
                message(
                    self.parsed.path,
                    f"the header given belongs to the file {str(self.header.path)!r}, "
                    "not to this LoRA",
                    "Read the header and parse the LoRA from the same file",
                )
            )
        if not math.isfinite(self.strength):
            raise InvalidDeltaValue(
                f"the LoRA strength must be a finite number, not {self.strength}. "
                "Use a number such as 1.0"
            )

    @property
    def source_blocks(self) -> int:
        """The block count of the generation the LoRA was made for."""
        return self.origin.blocks

    @classmethod
    def of(
        cls,
        header: SafetensorsHeader,
        parsed: ParsedLora,
        strength: float,
        weights: BlockWeights,
        *,
        mapped_blocks: int,
        source_blocks: int | None = None,
    ) -> "LoraSource":
        """A source whose generation is `source_blocks` if given, else stamp, else a guess.

        `mapped_blocks` is the block count of the profile `parsed` was read against.
        InvalidSourceGeneration if `source_blocks` is unknown or below what the blocks need.
        """
        stamp, _ = read_stamp(parsed.metadata)
        origin = resolve_source_from_floor(parsed.path, _blocks_floor(parsed), source_blocks, stamp)
        return cls(header, parsed, strength, weights, origin, mapped_blocks)

    @classmethod
    def remapped(
        cls,
        header: SafetensorsHeader,
        original: ParsedLora,
        strength: float,
        weights: BlockWeights,
        target_profile: ArchProfile,
        *,
        source_blocks: int | None = None,
    ) -> "LoraSource":
        """A source whose blocks are moved in memory to the generation of `target_profile`.

        `original` is the LoRA as the file reads. The source generation is chosen like in
        `of`. The mapping is the one of the `remap` command (`manifest_between`); a block the
        manifest inserts gets no module. LoraGenerationMismatch when the LoRA was not made for
        fewer blocks than the target; InvalidSourceGeneration as in `of`.
        """
        stamp, _ = read_stamp(original.metadata)
        origin = resolve_source_from_floor(
            original.path, _blocks_floor(original), source_blocks, stamp
        )
        target = target_profile.generation.blocks
        if origin.blocks >= target:
            raise LoraGenerationMismatch(
                message(
                    original.path,
                    f"the LoRA was made for {origin.blocks} blocks and the model has {target}: "
                    "there is nothing to remap in memory",
                    "Use the LoRA as it is, or a LoRA made for fewer blocks than the model",
                )
            )
        parsed = retarget_lora(original, manifest_between(origin.blocks, target), target_profile)
        marker = MemoryRemap(original, origin.blocks, target)
        return cls(header, parsed, strength, weights, origin, target, marker)
