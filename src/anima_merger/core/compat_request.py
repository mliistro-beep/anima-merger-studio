"""What a compatibility check is asked to do: 2 to 8 LoRAs, and optionally the base checkpoint.

Each LoRA is a `MergeEntry` of the LoRA merge (header, strength, block weights, generation it
was made for): the check measures the LoRAs the way a merge with those inputs would combine
them, so a strength (negative allowed) and the block weights of an entry change what is
measured. Block weights must be for the generation the LoRAs end up in, the largest one among
them; a LoRA of a smaller generation is moved to it in memory, as `lora-merge` does.

The base checkpoint is optional. With it the check also says how large the sum of the updates is
against the weights it changes. It must be a checkpoint of that same generation.
"""

from dataclasses import dataclass
from typing import Final

from anima_merger.core.compat_errors import InvalidCompatRequest
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_merge_request import LoraMergeRequest, MergeEntry

MAX_COMPAT_LORAS: Final = 8
MIN_COMPAT_LORAS: Final = 2


@dataclass(frozen=True)
class CompatRequest:
    """The inputs of one compatibility check; see the module text."""

    loras: tuple[MergeEntry, ...]
    base: SafetensorsHeader | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "loras", tuple(self.loras))
        count = len(self.loras)
        if count < MIN_COMPAT_LORAS:
            raise InvalidCompatRequest(
                f"a compatibility check compares LoRAs with each other and {count} "
                f"{'was' if count == 1 else 'were'} given. Add at least one more LoRA "
                "(a check needs 2 to " + str(MAX_COMPAT_LORAS) + ")"
            )
        if count > MAX_COMPAT_LORAS:
            raise InvalidCompatRequest(
                f"{count} LoRAs were given, but a compatibility check takes at most "
                f"{MAX_COMPAT_LORAS}: the pairs grow with the square of the number. Check "
                "the LoRAs in groups, or remove some"
            )
        if self.base is not None and not isinstance(self.base, SafetensorsHeader):
            raise InvalidCompatRequest(
                "the base checkpoint must be a safetensors header read with read_header. "
                "Read the checkpoint file and pass its header, or leave the base out"
            )

    def merge_request(self) -> LoraMergeRequest:
        """The LoRA merge request with the same LoRAs: it recognizes and remaps the inputs."""
        return LoraMergeRequest(self.loras)
