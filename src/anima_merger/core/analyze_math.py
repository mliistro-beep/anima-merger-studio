"""Sums over whole tensors in float64, for the analysis and the comparison.

The values of a tensor are float32 (the reader converts everything to it); the sums are made in
float64 over chunks of `CHUNK` elements, so a square of the largest float32 value (about 1e77)
cannot overflow, a tensor of 130 million values (the llm_adapter embedding) does not need a
second full-size copy in float64, and the rounding error stays far below the float32 values
themselves. Chunks are added in order, so the result is the same on every run.
"""

import math
from dataclasses import dataclass

import torch

CHUNK = 1 << 22


def sum_squares(tensor: torch.Tensor) -> float:
    """The sum of the squares of all the values, in float64 (the values must be finite)."""
    flat = tensor.reshape(-1)
    total = 0.0
    for start in range(0, flat.numel(), CHUNK):
        wide = flat[start : start + CHUNK].to(torch.float64)
        total += float(torch.dot(wide, wide))
    return total


@dataclass(frozen=True)
class PairSums:
    """Float64 sums over the values of two tensors of the same shape."""

    a_squares: float
    b_squares: float
    dot: float
    delta_squares: float


def pair_sums(first: torch.Tensor, second: torch.Tensor) -> PairSums:
    """Sum of a*a, b*b, a*b and (a-b)*(a-b), where the difference is made in float64."""
    a_sq = b_sq = dot = delta_sq = 0.0
    flat_a, flat_b = first.reshape(-1), second.reshape(-1)
    for start in range(0, flat_a.numel(), CHUNK):
        a = flat_a[start : start + CHUNK].to(torch.float64)
        b = flat_b[start : start + CHUNK].to(torch.float64)
        delta = a - b
        a_sq += float(torch.dot(a, a))
        b_sq += float(torch.dot(b, b))
        dot += float(torch.dot(a, b))
        delta_sq += float(torch.dot(delta, delta))
    return PairSums(a_sq, b_sq, dot, delta_sq)


def norm(squares: float) -> float:
    return math.sqrt(squares)
