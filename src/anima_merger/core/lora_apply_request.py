"""What a bake is asked to do: a checkpoint, one or more LoRAs and the options of the output.

A `BakeRequest` is immutable and checked when it is made. Each `LoraEntry` has the LoRA header,
its strength (any finite number, negative subtracts the LoRA), its block weights (built for the
profile of the checkpoint; `check_bake` verifies that) and, optionally, the generation the LoRA
was made for (else the stamp of the file, else a guess from its blocks). The same LoRA file may
be given more than once, for example with different block weights: the updates add up, and
`check_bake` warns so it is not a mistake. At most `MAX_BAKE_LORAS` LoRAs fit the recipe.

`precision` None keeps the stored type of each tensor, as a merge does. `output_prefix` has the
rules of `MergeRequest`: one of the two prefixes the app writes, or None to keep the one of the
checkpoint. `hash_sources` computes the SHA-256 of every file for the recipe.
"""

import math
from dataclasses import dataclass

from anima_merger.core.arch import PREFIXES
from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.lora_apply_errors import InvalidBakeRequest
from anima_merger.core.merge_request import DEFAULT_OUTPUT_PREFIX
from anima_merger.core.precision import Precision
from anima_merger.core.remap_errors import UnknownPrefix
from anima_merger.core.source_limits import MAX_BAKE_LORAS
from anima_merger.core.weights import BlockWeights


@dataclass(frozen=True)
class LoraEntry:
    """One LoRA of a bake; see the module text."""

    header: SafetensorsHeader
    strength: float
    weights: BlockWeights
    source_blocks: int | None = None

    def __post_init__(self) -> None:
        name = short_text(self.header.path.name)
        strength = self.strength
        if (
            isinstance(strength, bool)
            or not isinstance(strength, int | float)
            or not math.isfinite(strength)
        ):
            raise InvalidBakeRequest(
                f"the strength of the LoRA {name} must be a finite number, not "
                f"{short_text(strength)}. Use a number such as 1.0, or a negative one to "
                "subtract the LoRA"
            )
        blocks = self.source_blocks
        if blocks is not None and (isinstance(blocks, bool) or not isinstance(blocks, int)):
            raise InvalidBakeRequest(
                f"the generation the LoRA {name} was made for must be a whole number of blocks "
                f"or none, not {short_text(blocks)}. Type a block count such as 28, or leave "
                "it empty"
            )


@dataclass(frozen=True)
class BakeRequest:
    """The inputs and options of one bake; see the module text."""

    checkpoint: SafetensorsHeader
    loras: tuple[LoraEntry, ...]
    precision: Precision | None = None
    output_prefix: str | None = DEFAULT_OUTPUT_PREFIX
    hash_sources: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "loras", tuple(self.loras))
        if not self.loras:
            raise InvalidBakeRequest(
                "a bake needs at least one LoRA and none was given. Add the LoRA to apply"
            )
        if len(self.loras) > MAX_BAKE_LORAS:
            raise InvalidBakeRequest(
                f"{len(self.loras)} LoRAs were given, but a bake records at most "
                f"{MAX_BAKE_LORAS}. Bake the LoRAs in two steps, or remove some"
            )
        if self.output_prefix is not None and self.output_prefix not in PREFIXES:
            raise UnknownPrefix(
                f"{short_text(self.output_prefix)} is not a prefix this app writes "
                f"({' or '.join(repr(p) for p in PREFIXES)}). Choose one of those two, or keep "
                "the prefix of the checkpoint"
            )
