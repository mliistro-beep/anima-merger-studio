"""Merge methods as pure tensor functions: fp32 math on tensors of one shape, no files, no Qt.

The merge job over a file (M1.8) calls these one tensor at a time; here only a tensor and a float
weight `w` (from `core.weights`) come in. Values outside 0-1 are allowed, NaN and infinity are
refused (`InvalidMethodWeight`). Inputs are never modified and the result is always a new float32
tensor. A shape mismatch is `ShapeMismatch`; a NaN or infinity in the result is `NonFiniteResult`
(it is never returned silently). Peak memory is about the size of the inputs: dot products are
summed in float64 a chunk at a time. Buffers and copied groups are not handled here.

Plain methods: `weighted_sum` (w = 0 is exactly A, w = 1 exactly B), `add_difference`
(w = 0 is exactly A), `slerp` (arc over the whole tensor; falls back to the weighted sum when a
norm is zero or the tensors are nearly parallel or opposite, see `SLERP_MIN_SIN`).

Automatic methods all follow one rule, `result = A + w * (automatic_result - A)`, so w = 0 always
gives A and w = 1 the full automatic result:

- `model_stock` (arXiv 2403.19522, formula written from the paper): the others are averaged and
  the anchor moves by t = k cos / (1 + (k - 1) cos); `model_stock_ratio` gives t.
- `cosine_a` and `cosine_b` (two passes, see `methods_cosine.py`): `tensor_similarity` over each
  tensor, `cosine_range` over all of them, then a ratio k per tensor. With A as the reference the
  tensors most like each other stay as in A and the most different are taken from B; with B as
  the reference it is the other way round. Whether this gives "better" images is unverified on
  Anima.

`methods_registry.py` describes the methods as data for the GUI and the CLI.
"""

import math
from collections.abc import Sequence

import torch

from anima_merger.core.methods_cosine import CosineRange, cosine_range, cosine_ratio
from anima_merger.core.methods_errors import (
    EmptySimilarities,
    InvalidMethodWeight,
    InvalidTrim,
    MethodError,
    NonFiniteResult,
    ShapeMismatch,
    TooFewModels,
    UnknownMethod,
    non_finite_message,
)
from anima_merger.core.methods_registry import METHODS, MethodInfo, method_info

__all__ = [
    "CosineRange",
    "EmptySimilarities",
    "InvalidMethodWeight",
    "InvalidTrim",
    "METHODS",
    "MethodError",
    "MethodInfo",
    "NonFiniteResult",
    "SLERP_MIN_SIN",
    "ShapeMismatch",
    "TooFewModels",
    "UnknownMethod",
    "add_difference",
    "cosine_a",
    "cosine_b",
    "cosine_range",
    "cosine_ratio",
    "method_info",
    "model_stock",
    "model_stock_ratio",
    "slerp",
    "tensor_similarity",
    "weighted_sum",
]


# Tensors whose angle has a sine below this are merged with the weighted sum. For an angle of
# 1e-3 radians slerp and the straight line differ by about omega^2 / 6 = 2e-7 (relative), which is
# the rounding of one float32 value, so nothing is lost. Near pi the threshold is also a cliff:
# just inside it the weighted sum at w = 0.5 gives a vector of almost zero norm, just outside it
# slerp keeps the norm at the average of the two. That is acceptable because real model tensors
# are never opposite (measured cosines are around 0.9999 for related models).
SLERP_MIN_SIN = 1e-3
_MIN_DENOMINATOR = 1e-9
_FLOAT32_MAX = float(torch.finfo(torch.float32).max)
_CHUNK = 1 << 20  # elements per float64 chunk: about 8 MB of scratch, whatever the tensor size


def _check_weight(w: float) -> float:
    value = float(w)
    if not math.isfinite(value):
        raise InvalidMethodWeight(
            f"the weight {value} is not a finite number. Type a number such as 0.5."
        )
    return value


def _same_shape(first: torch.Tensor, others: Sequence[tuple[str, torch.Tensor]]) -> None:
    for role, tensor in others:
        if tensor.shape != first.shape:
            raise ShapeMismatch(
                f"{role} has shape {tuple(tensor.shape)} but A has {tuple(first.shape)}. "
                "Use models of the same architecture and size."
            )


def _checked(result: torch.Tensor) -> torch.Tensor:
    if not bool(torch.isfinite(result).all()):
        raise NonFiniteResult(non_finite_message("the result"))
    return result


def _require_finite(what: str, *values: float) -> None:
    if not all(math.isfinite(value) for value in values):
        raise NonFiniteResult(non_finite_message(what))


def _f32(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to(torch.float32)


def _copy32(tensor: torch.Tensor) -> torch.Tensor:
    """A new float32 tensor with the same bits (for a float32 input), even NaN and -0.0."""
    return tensor.to(torch.float32, copy=True)


def _blend(a: torch.Tensor, b: torch.Tensor, factor: float) -> torch.Tensor:
    """`a * (1 - factor) + b * factor`; factor 0 is a copy of A and 1 a copy of B, unread other."""
    if factor == 0.0:
        return _copy32(a)
    if factor == 1.0:
        return _copy32(b)
    result = _f32(a) * (1.0 - factor)
    result.add_(_f32(b), alpha=factor)
    return _checked(result)


def weighted_sum(a: torch.Tensor, b: torch.Tensor, w: float) -> torch.Tensor:
    """`a * (1 - w) + b * w`; w = 0 is a copy of A and w = 1 a copy of B, bit for bit.

    At w = 0 (or 1) the other tensor is not read, so a NaN or infinity in it cannot matter.
    """
    weight = _check_weight(w)
    _same_shape(a, [("B", b)])
    return _blend(a, b, weight)


def add_difference(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, w: float) -> torch.Tensor:
    """`a + (b - c) * w`; w = 0 is a copy of A (B and C are not read), b equal to c gives A.

    An overflow of `b - c` at a nonzero weight is a true error (`NonFiniteResult`).
    """
    weight = _check_weight(w)
    _same_shape(a, [("B", b), ("C", c)])
    if weight == 0.0:
        return _copy32(a)
    result = _f32(b) - _f32(c)
    result.mul_(weight)
    result.add_(_f32(a))
    return _checked(result)


def _dot64(x: torch.Tensor, y: torch.Tensor) -> float:
    """Dot product of two float32 tensors, summed in float64 a chunk at a time."""
    flat_x, flat_y = x.reshape(-1), y.reshape(-1)
    total = 0.0
    for start in range(0, flat_x.numel(), _CHUNK):
        part_x = flat_x[start : start + _CHUNK].to(torch.float64)
        part_y = flat_y[start : start + _CHUNK].to(torch.float64)
        total += float(torch.dot(part_x, part_y))
    return total


def slerp(a: torch.Tensor, b: torch.Tensor, w: float) -> torch.Tensor:
    """Spherical interpolation of the whole flattened tensor, norms interpolated linearly.

    The cosine is summed in float64 and clamped to [-1, 1] (a float32 sum can give 1.0009, and
    acos of that is NaN). If either norm is zero, or the sine of the angle is below
    `SLERP_MIN_SIN` (nearly parallel, or nearly opposite where no unique path exists), the result
    is `weighted_sum`. w = 0 is exactly A and w = 1 exactly B; w outside 0-1 extrapolates.
    """
    weight = _check_weight(w)
    _same_shape(a, [("B", b)])
    if weight in (0.0, 1.0):
        return _copy32(a if weight == 0.0 else b)
    fa, fb = _f32(a), _f32(b)
    sq_a, sq_b, dot = _dot64(fa, fa), _dot64(fb, fb), _dot64(fa, fb)
    _require_finite("a tensor", sq_a, sq_b, dot)
    norm_a, norm_b = math.sqrt(sq_a), math.sqrt(sq_b)
    if norm_a == 0.0 or norm_b == 0.0:
        return weighted_sum(fa, fb, weight)
    cosine = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    omega = math.acos(cosine)
    sin_omega = math.sin(omega)
    if sin_omega < SLERP_MIN_SIN:
        return weighted_sum(fa, fb, weight)
    norm = (1.0 - weight) * norm_a + weight * norm_b
    coef_a = norm / norm_a * math.sin((1.0 - weight) * omega) / sin_omega
    coef_b = norm / norm_b * math.sin(weight * omega) / sin_omega
    if max(abs(coef_a), abs(coef_b)) > _FLOAT32_MAX:
        # Not rescaled on purpose: only tensors with norms about 1e38 apart get here.
        raise NonFiniteResult(
            "slerp cannot be computed: the two tensors differ too much in size (their norms are "
            "far apart). Use the weighted sum for this model, or check that the sources are not "
            "damaged."
        )
    result = fa * coef_a
    result.add_(fb, alpha=coef_b)
    return _checked(result)


def _offset_gram(anchor: torch.Tensor, others: Sequence[torch.Tensor]) -> list[list[float]]:
    """Dot products between the offsets `other - anchor`, in float64, a chunk at a time."""
    count = len(others)
    gram = [[0.0] * count for _ in range(count)]
    flat_anchor = anchor.reshape(-1)
    flat_others = [other.reshape(-1) for other in others]
    for start in range(0, flat_anchor.numel(), _CHUNK):
        end = start + _CHUNK
        base = flat_anchor[start:end].to(torch.float64)
        offsets = [flat[start:end].to(torch.float64) - base for flat in flat_others]
        for i, first in enumerate(offsets):
            for j in range(i, count):
                gram[i][j] += float(torch.dot(first, offsets[j]))
    return gram


def _stock_ratio(gram: list[list[float]]) -> float:
    count = len(gram)
    _require_finite("an offset", *(value for row in gram for value in row))
    if any(gram[i][i] <= 0.0 for i in range(count)):
        return 0.0
    cosines = [
        max(-1.0, min(1.0, gram[i][j] / math.sqrt(gram[i][i] * gram[j][j])))
        for i in range(count)
        for j in range(i + 1, count)
    ]
    cosine = sum(cosines) / len(cosines)
    denominator = 1.0 + (count - 1) * cosine
    if cosine <= 0.0 or denominator < _MIN_DENOMINATOR:
        return 0.0
    return min(1.0, count * cosine / denominator)


def _stock_inputs(
    anchor: torch.Tensor, others: Sequence[torch.Tensor]
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    if len(others) < 2:
        raise TooFewModels(
            f"Model Stock needs at least two models besides the anchor, and got {len(others)}. "
            "Add another model, or use another method such as the weighted sum."
        )
    _same_shape(anchor, [(f"other {i}", other) for i, other in enumerate(others, start=1)])
    return _f32(anchor), [_f32(other) for other in others]


def model_stock_ratio(anchor: torch.Tensor, others: Sequence[torch.Tensor]) -> float:
    """The Model Stock factor t of one tensor, in [0, 1]: `k cos / (1 + (k - 1) cos)`.

    k is the number of others and cos the mean of the pairwise cosines between the offsets
    `other - anchor` (float64, each clamped to [-1, 1]). t is 0 when an offset has zero norm,
    when cos <= 0 or when the denominator is near zero: the anchor is kept, never amplified.
    """
    fa, fothers = _stock_inputs(anchor, others)
    return _stock_ratio(_offset_gram(fa, fothers))


def model_stock(anchor: torch.Tensor, others: Sequence[torch.Tensor], w: float) -> torch.Tensor:
    """Model Stock (arXiv 2403.19522): `anchor + w * t * (mean(others) - anchor)`.

    Two or more others are needed (`TooFewModels` otherwise). w = 0 is exactly the anchor.
    """
    weight = _check_weight(w)
    fa, fothers = _stock_inputs(anchor, others)
    if weight == 0.0:
        return _copy32(anchor)
    ratio = _stock_ratio(_offset_gram(fa, fothers))
    if ratio == 0.0:
        return fa.clone()
    result = fothers[0].clone()
    for other in fothers[1:]:
        result.add_(other)
    result.mul_(1.0 / len(fothers))
    result.sub_(fa)
    result.mul_(weight * ratio)
    result.add_(fa)
    return _checked(result)


def tensor_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine of two whole tensors, summed in float64 and clamped to [-1, 1].

    Identical tensors give exactly 1. Two tensors with zero norm are identical, so 1; if only one
    has zero norm there is no direction to compare and the answer is 0 (neither similar nor
    opposite). NaN or infinity in a tensor raises `NonFiniteResult`.
    """
    _same_shape(a, [("B", b)])
    fa, fb = _f32(a), _f32(b)
    sq_a, sq_b, dot = _dot64(fa, fa), _dot64(fb, fb), _dot64(fa, fb)
    _require_finite("a tensor", sq_a, sq_b, dot)
    if sq_a == 0.0 or sq_b == 0.0:
        return 1.0 if sq_a == sq_b else 0.0
    return max(-1.0, min(1.0, dot / math.sqrt(sq_a * sq_b)))


def cosine_a(
    a: torch.Tensor, b: torch.Tensor, similarity: float, similarity_range: CosineRange, w: float
) -> torch.Tensor:
    """Cosine with A as the reference: `A + w * k * (B - A)`, k from `cosine_ratio`.

    It is computed as `A * (1 - f) + B * f` with f = w * k, which does not overflow where the
    result is finite. f = 0 (so always w = 0) is a copy of A, f = 1 a copy of B.

    The automatic result is `A + k * (B - A)`: tensors similar to B's are kept from A, the most
    different ones are taken from B; w scales the whole step, so w = 0 is exactly A and w = 1 is
    the automatic result. That "better" results come from this is not verified on Anima.
    """
    weight = _check_weight(w)
    _same_shape(a, [("B", b)])
    return _blend(a, b, weight * cosine_ratio(similarity, similarity_range))


def cosine_b(
    a: torch.Tensor, b: torch.Tensor, similarity: float, similarity_range: CosineRange, w: float
) -> torch.Tensor:
    """Cosine with B as the reference: automatic result `B + k * (A - B)`, then the A-based rule.

    The result is `A + w * (auto - A) = A + w * (1 - k) * (B - A)`: the most similar tensors
    take B, the most different keep A; w = 0 is exactly A and w = 1 is the automatic result (up
    to float32 rounding). That "better" results come from this is not verified on Anima.
    """
    weight = _check_weight(w)
    _same_shape(a, [("B", b)])
    return _blend(a, b, weight * (1.0 - cosine_ratio(similarity, similarity_range)))
