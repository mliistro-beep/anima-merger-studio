"""What parse_lora returns: the modules of a LoRA file, resolved against the profiles."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from anima_merger.core.arch import Component, LoraTarget

_ALPHA_ROUNDING = 1e-2  # an 8-bit mantissa (BF16) is off by at most 0.4 percent

LoraFileFormat = Literal["kohya", "peft"]
# Where an alpha came from: the `.alpha` tensor of the module, or the rank when the file has
# none. The rule (ComfyUI) is written in full in lora_format/alpha.py.
AlphaSource = Literal["tensor", "rank"]


@dataclass(frozen=True)
class LoraModule:
    """One module of a LoRA: the keys of its tensors and its rank and alpha."""

    target: LoraTarget
    down_key: str  # lora_down.weight (kohya) or lora_A.weight (PEFT): shape [rank, in]
    up_key: str  # lora_up.weight (kohya) or lora_B.weight (PEFT): shape [out, rank]
    alpha_key: str | None  # the alpha tensor; None when the file has none (alpha = rank)
    rank: int
    alpha: float
    alpha_source: AlphaSource

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError(f"a LoRA module needs a rank of 1 or more, not {self.rank}")
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError(f"a LoRA module needs an alpha of 0 or more, not {self.alpha}")

    @property
    def scale(self) -> float:
        """The factor the LoRA update is multiplied by before the user's weight: alpha / rank."""
        return self.alpha / self.rank


@dataclass(frozen=True)
class ParsedLora:
    """A LoRA file understood against an architecture profile."""

    path: Path
    file_format: LoraFileFormat
    modules: tuple[LoraModule, ...]  # in the layout order of the profile
    # The modules of the `lora_te_*` part (kohya files only), in the layout order of the Qwen3
    # 0.6B text encoder. Their targets have part "text_encoder" and canonical `model.` paths.
    text_encoder_modules: tuple[LoraModule, ...]
    # The named sizes (C, T, A...) derived from the LoRA itself; only the ones its modules use.
    sizes: Mapping[str, int]
    # The same for the text encoder part (E, Q, K, F...): its own sizes, never mixed with the DiT.
    text_encoder_sizes: Mapping[str, int]
    # The `ss_network_alpha` the training tool wrote in the metadata: information only, no loader
    # reads it. None when the file has none or when the text is not a number (see below).
    metadata_alpha: float | None
    # True when the metadata has a `ss_network_alpha` that is not a plain number. The file is
    # still accepted: a LoRA that ComfyUI loads must not be refused because of a metadata text.
    metadata_alpha_unreadable: bool
    # The metadata of the file, read-only and as it is in the header (the same object, not a
    # copy): it is free text, so whatever shows it must escape and shorten it. The Turbo check
    # reads a few of its keys.
    metadata: Mapping[str, str]

    @property
    def components(self) -> frozenset[Component]:
        """The DiT components the modules belong to (self_attn, cross_attn, mlp, adaln).

        A LoRA without "adaln" leaves the adaLN modulation of every block untouched, so a block
        weight set for that component has no effect on it. The text encoder part is not counted.
        """
        return frozenset(m.target.component for m in self.modules if m.target.component)

    @property
    def metadata_alpha_disagrees(self) -> bool:
        """True when the metadata alpha differs from the alpha applied by some module.

        This is what the user is warned about: the training tool wrote alpha X but the loaders
        apply Y. The comparison tolerates the rounding of an alpha tensor stored in BF16.
        """
        written = self.metadata_alpha
        if written is None:
            return False
        applied = (*self.modules, *self.text_encoder_modules)
        return any(
            not math.isclose(module.alpha, written, rel_tol=_ALPHA_ROUNDING, abs_tol=0.0)
            for module in applied
        )
