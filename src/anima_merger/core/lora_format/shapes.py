"""Shape checks of one LoRA module against a layout, without a checkpoint.

The layout (the DiT profile or the text encoder one) writes each linear weight as (out, in) in
named sizes (factor x symbol). The LoRA carries the same sizes in its own tensors: up is
[out, rank] and down is [rank, in]. The first module of the layout that uses a symbol gives its
value, and every other module must agree.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from anima_merger.core.arch import LoraTarget, TensorSpec
from anima_merger.core.io import TensorInfo, short_text
from anima_merger.core.lora_format.errors import LoraShapeMismatch
from anima_merger.core.messages import message

MAX_LORA_RANK = 4096  # real LoRA have a rank of 4 to 256; above this the file is not a normal LoRA

_ADVICE = (
    "The LoRA was probably made for a different model. Use a LoRA made for the same Anima "
    "generation as your checkpoint"
)
_TEXT_ENCODER_ADVICE = (
    "The text encoder part of the LoRA was probably made for a different text encoder. Use a "
    "LoRA made for Anima"
)


class LoraLayout(Protocol):
    """What the shape check needs of a profile: ArchProfile and TextEncoderProfile both fit."""

    @property
    def tensors(self) -> Mapping[str, TensorSpec]: ...

    @property
    def size_names(self) -> Mapping[str, str]: ...

    @property
    def lora_targets(self) -> Mapping[str, LoraTarget]: ...


def module_rank(path: Path, target: LoraTarget, down: TensorInfo, up: TensorInfo) -> int:
    """The rank of a module: down is [rank, in], up is [out, rank], both plain matrices.

    Raises LoraShapeMismatch for a rank of 0, for different ranks in down and up, and for a rank
    above MAX_LORA_RANK.
    """
    for info in (down, up):
        if len(info.shape) != 2:
            raise LoraShapeMismatch(
                message(
                    path,
                    f"{short_text(info.name)} of module {target.module} has shape "
                    f"{short_text(list(info.shape))}, "
                    "not a plain matrix",
                    "Only plain LoRA on linear layers is supported (convolution LoRA is not)",
                )
            )
    rank = down.shape[0]
    if rank != up.shape[1]:
        raise LoraShapeMismatch(
            message(
                path,
                f"module {target.module} has rank {rank} in its down tensor but rank "
                f"{up.shape[1]} in its up tensor",
                "The file is damaged or mixes two LoRAs. Save or download it again",
            )
        )
    if rank < 1:
        raise LoraShapeMismatch(
            message(
                path,
                f"module {target.module} has rank 0, so it holds no change",
                "The file is damaged or empty. Save or download it again",
            )
        )
    if rank > MAX_LORA_RANK:
        raise LoraShapeMismatch(
            message(
                path,
                f"module {target.module} has rank {rank}, above the limit of {MAX_LORA_RANK}; "
                "normal LoRA have a rank far below it (usually 4 to 256)",
                "The file is damaged or is not a normal LoRA. Download it again or use another one",
            )
        )
    return rank


def fit_sizes(
    path: Path,
    layout: LoraLayout,
    target: LoraTarget,
    out_width: int,
    in_width: int,
    sizes: Mapping[str, int],
) -> dict[str, int]:
    """`sizes` plus what this module defines; LoraShapeMismatch when it disagrees with it."""
    out_dim, in_dim = layout.tensors[target.weight_key].shape
    what = "text encoder module" if target.part == "text_encoder" else "module"
    advice = _TEXT_ENCODER_ADVICE if target.part == "text_encoder" else _ADVICE
    result = dict(sizes)
    for side, (factor, symbol), found in (
        ("output", out_dim, out_width),
        ("input", in_dim, in_width),
    ):
        name = layout.size_names.get(symbol, symbol)
        known = result.get(symbol)
        if known is None:
            if found < 1:
                raise LoraShapeMismatch(
                    message(
                        path,
                        f"{what} {target.module} has {side} width {found}, so it holds "
                        f"no {name} ({symbol})",
                        "The file is damaged or empty. Save or download it again",
                    )
                )
            if found % factor:
                raise LoraShapeMismatch(
                    message(
                        path,
                        f"{what} {target.module} has {side} width {found}, which should be "
                        f"{factor} times the {name} ({symbol}) and is not a multiple of {factor}",
                        advice,
                    )
                )
            result[symbol] = found // factor
        elif found != factor * known:
            raise LoraShapeMismatch(
                message(
                    path,
                    f"{what} {target.module} has {side} width {found}, but the {name} "
                    f"({symbol}) of the other modules is {known}, so {factor * known} was "
                    "expected",
                    advice,
                )
            )
    return result
