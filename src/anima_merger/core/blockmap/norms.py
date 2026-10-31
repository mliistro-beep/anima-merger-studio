"""The size of the update a LoRA module makes, without building the update.

The update of a module is dW = scale * up @ down, with up [out, rank] and down [rank, in]. Its
squared Frobenius norm is trace(dW^T dW) = scale^2 * sum((up^T up) * (down down^T)), where both
Gram matrices are only rank x rank: the out x in matrix (up to 8192 x 2048 in Anima) is never
built. The sum is done in float64.
"""

import math

import torch

from anima_merger.core.blockmap.errors import InvalidFactors

_ADVICE = "The file is damaged or is not a plain LoRA. Save or download it again"


def delta_energy(down: torch.Tensor, up: torch.Tensor, scale: float) -> float:
    """||scale * up @ down||_F^2 in float64; never negative.

    Mathematically the sum is >= 0, but when the update cancels almost exactly the rounding can
    leave a result a few ulps below zero; such a value is returned as 0.0. Anything that does
    not fit (not 2-D, different ranks, a scale that is negative or not finite) raises
    InvalidFactors.
    """
    if down.ndim != 2 or up.ndim != 2:
        raise InvalidFactors(
            f"the LoRA tensors must be matrices, not shapes {tuple(down.shape)} and "
            f"{tuple(up.shape)}. {_ADVICE}"
        )
    if down.shape[0] != up.shape[1]:
        raise InvalidFactors(
            f"the rank of the down matrix ({down.shape[0]}) differs from the rank of the up "
            f"matrix ({up.shape[1]}). {_ADVICE}"
        )
    if not math.isfinite(scale) or scale < 0:
        raise InvalidFactors(
            f"the scale (alpha / rank) must be a number of 0 or more, not {scale}. {_ADVICE}"
        )
    low, high = down.to(torch.float64), up.to(torch.float64)
    gram_up = high.T @ high
    gram_down = low @ low.T
    total = float((gram_up * gram_down).sum())
    return max(total, 0.0) * scale * scale
