"""The update a LoRA module makes to a checkpoint weight, in one place.

dW = weight * scale * (up @ down), with down [rank, in], up [out, rank] and scale = alpha / rank.
The bake, the LoRA merge, the resize, the extraction and the compatibility checks all build on
the pieces here: `read_factors`, `module_delta` (with `module_delta_for`, which takes the scale
from the module) and `effective_weight`. The index that
tells which modules change which checkpoint key is in lora_delta_index.py.

Everything is pure: no input tensor is changed and every result is a new float32 tensor.
"""

import math

import torch

from anima_merger.core.io_tensor_data import TensorReader
from anima_merger.core.lora_delta_errors import (
    DAMAGED_ADVICE,
    InvalidDeltaValue,
    LoraFileMismatch,
)
from anima_merger.core.lora_delta_shapes import check_factor_shapes
from anima_merger.core.lora_delta_source import LoraSource
from anima_merger.core.lora_delta_weight import effective_weight
from anima_merger.core.lora_format import LoraModule
from anima_merger.core.messages import message

__all__ = ["effective_weight", "module_delta", "module_delta_for", "read_factors"]


def read_factors(
    reader: TensorReader, source: LoraSource, module: LoraModule
) -> tuple[torch.Tensor, torch.Tensor]:
    """The (down [rank, in], up [out, rank]) matrices of a module, as new float32 tensors.

    `reader` must be open on the file of `source` (LoraFileMismatch otherwise). Both tensors must
    be matrices whose rank is the rank the module was parsed with; anything else raises
    InvalidLoraFactors naming the file. Read errors of the reader propagate unchanged.
    """
    path = reader.header.path
    if path != source.parsed.path:
        raise LoraFileMismatch(
            message(
                source.parsed.path,
                f"the reader is open on {str(path)!r}, not on this LoRA",
                "Open the tensors of the LoRA file the module belongs to",
            )
        )
    down = reader.read(module.down_key)
    up = reader.read(module.up_key)
    check_factor_shapes(
        tuple(down.shape), tuple(up.shape), rank=module.rank, path=path, module=module.target.module
    )
    return down, up


def module_delta_for(
    module: LoraModule, down: torch.Tensor, up: torch.Tensor, weight: float
) -> torch.Tensor:
    """`module_delta` with the scale of the module (alpha / rank), never its alpha.

    The factors must have the rank of the module (InvalidLoraFactors otherwise).
    """
    check_factor_shapes(tuple(down.shape), tuple(up.shape), rank=module.rank)
    return module_delta(down, up, module.scale, weight)


def module_delta(down: torch.Tensor, up: torch.Tensor, scale: float, weight: float) -> torch.Tensor:
    """weight * scale * (up @ down) as a new float32 tensor of shape [out, in].

    `weight` may be negative (the update is subtracted); `scale` (alpha / rank) must be 0 or
    more and both must be finite. A scale of 0 (alpha 0) or a weight of 0 gives zeros. Factors
    that are not matrices or whose ranks differ raise InvalidLoraFactors; a bad number, or an
    update that does not fit float32, raises InvalidDeltaValue.
    """
    check_factor_shapes(tuple(down.shape), tuple(up.shape))
    if not math.isfinite(scale) or scale < 0:
        raise InvalidDeltaValue(
            f"the scale (alpha / rank) must be a number of 0 or more, not {scale}. {DAMAGED_ADVICE}"
        )
    if not math.isfinite(weight):
        raise InvalidDeltaValue(
            f"the weight must be a finite number, not {weight}. Use a number such as 1.0"
        )
    delta = (up.to(torch.float32) @ down.to(torch.float32)) * (weight * scale)
    if not bool(torch.isfinite(delta).all()):
        raise InvalidDeltaValue(
            "the update is too large for float32 (values beyond 3.4e38). Use a smaller weight "
            "or strength, or check that the LoRA file is not damaged"
        )
    return delta
