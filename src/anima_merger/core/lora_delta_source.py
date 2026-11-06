"""LoraSource: a parsed LoRA with the strength and block weights it is applied with.

It also records which generation of Anima the LoRA was made for, because a LoRA of a smaller
generation parsed against a larger profile maps its blocks onto other layers without any error.
The generation is found like the `remap` command does (remap_lora_source.py): the generation
given by the caller, else the remap stamp of the file, else the smallest generation that holds
the blocks of the file (a guess, flagged in `origin.assumed`).
"""

import math
from dataclasses import dataclass

from anima_merger.core.arch import generation_containing_block, lora_generation
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_delta_errors import InvalidDeltaValue, LoraFileMismatch
from anima_merger.core.lora_format import ParsedLora
from anima_merger.core.messages import message
from anima_merger.core.remap_lora_source import SourceChoice, resolve_source_from_floor
from anima_merger.core.remap_stamp import read_stamp
from anima_merger.core.weights import BlockWeights


def _blocks_floor(parsed: ParsedLora) -> int:
    """The block count of the smallest generation that holds the blocks of the modules."""
    blocks = [m.target.block for m in parsed.modules if m.target.block is not None]
    spec = generation_containing_block(max(blocks)) if blocks else None
    return (spec or lora_generation()).blocks


@dataclass(frozen=True)
class LoraSource:
    """A parsed LoRA with its header (for the tensor shapes), strength and block weights.

    `origin.blocks` is the generation the LoRA was made for. `mapped_blocks` is the block count
    of the profile its modules were parsed against, which must be the checkpoint's. They are the
    same today; an in-memory remap (M2.2) will make a LoRA of a smaller generation usable by
    setting `mapped_blocks` to the larger one while `origin` keeps the original.
    """

    header: SafetensorsHeader
    parsed: ParsedLora
    strength: float  # the user's LoRA strength; may be negative
    weights: BlockWeights
    origin: SourceChoice
    mapped_blocks: int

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
