"""The measures of one module of the compatibility check, on the LoRA factors (needs torch).

A module of a LoRA is dW = factor * up @ down with factor = strength * block weight * alpha / rank
(its sign is the sign of the strength). The out x in matrix is never built; everything comes from
the r x r matrices of the factors:

- the inner product of two updates is tr((Ua^T Ub)(Db Da^T)) = sum of (Ua^T Ub) * (Da Db^T);
- the energy of one is the same with itself (`blockmap.norms.delta_energy`);
- the output directions of an update are the left singular vectors of the two QRs and the small
  SVD core (`core_left_basis`), cut at the rank that holds 90% of its energy (the same effective
  rank as the LoRA analysis); the overlap of two bases P and Q is ||P^T Q||_F^2 / min(kp, kq),
  from 0 (orthogonal directions) to 1 (the smaller one inside the other), and unrelated
  directions give about max(kp, kq) / out (the `chance` level).

Before any QR each matrix is divided by its largest absolute value and the factor takes the
scale, so values near the float32 limit cannot overflow it. A module whose update has an energy
above `MAX_MODULE_ENERGY` (1e150, a norm of 1e75: no real LoRA is near it) is a problem (a
result, not an exception): that bound keeps every sum of energies and inner products of the
check, over thousands of modules and up to 8 LoRAs, far below the float64 limit, so no sum can
overflow whatever the strengths are.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import torch

from anima_merger.core.blockmap.norms import delta_energy
from anima_merger.core.compat_module import ModuleInfo, ModuleMeasure, PairModule
from anima_merger.core.lora_analysis_weights import TOO_LARGE_PROBLEM, effective_ranks
from anima_merger.core.lora_merge_factors import core_left_basis


@dataclass(frozen=True, eq=False)
class Factors:
    """The factors of one module of one LoRA, scaled to at most 1, and the real scale."""

    down: torch.Tensor  # [r, in]
    up: torch.Tensor  # [out, r]
    scale: float  # signed: dW = scale * up @ down
    energy: float  # ||dW||_F^2; 0 means no update


MAX_MODULE_ENERGY: Final = 1e150


def prepare_factors(down: torch.Tensor, up: torch.Tensor, factor: float) -> Factors | str:
    """The factors ready to measure, or the text of the problem (numbers too large to measure)."""
    biggest_down, biggest_up = float(down.abs().max()), float(up.abs().max())
    if factor == 0.0 or biggest_down == 0.0 or biggest_up == 0.0:
        return Factors(down, up, 0.0, 0.0)
    scale = factor * biggest_down * biggest_up
    if not math.isfinite(scale):
        return TOO_LARGE_PROBLEM
    energy = scale * scale * delta_energy(down / biggest_down, up / biggest_up, 1.0)
    if not energy <= MAX_MODULE_ENERGY:  # also False for inf and NaN
        return TOO_LARGE_PROBLEM
    return Factors(down / biggest_down, up / biggest_up, scale, energy)


def inner_product(a: Factors, b: Factors) -> float:
    """<dW_a, dW_b> from the r x r matrices (float64), with the scales."""
    gram_up = a.up.double().T @ b.up.double()
    gram_down = a.down.double() @ b.down.double().T
    return a.scale * b.scale * float((gram_up * gram_down).sum())


def output_directions(factors: Factors) -> torch.Tensor:
    """The orthonormal output directions [out, k] holding 90% of the energy of the update."""
    basis, singular = core_left_basis(factors.down, factors.up)
    return basis[:, : effective_ranks(singular)[0]]


def _overlap(p: torch.Tensor, q: torch.Tensor) -> tuple[float, float]:
    """(overlap, chance) of two bases of the same space."""
    smaller, larger = sorted((p.shape[1], q.shape[1]))
    value = float((p.T @ q).square().sum()) / smaller
    return min(max(value, 0.0), 1.0), larger / p.shape[0]


def measure_module(
    info: ModuleInfo, parts: Mapping[int, Factors], base_energy: float | None
) -> ModuleMeasure:
    """The energies, inner products and overlaps of the LoRAs that have an update here."""
    active = {index: f for index, f in sorted(parts.items()) if f.energy > 0.0}
    bases = {index: output_directions(f) for index, f in active.items()} if len(active) > 1 else {}
    pairs: dict[tuple[int, int], PairModule] = {}
    indexes = list(active)
    for position, i in enumerate(indexes):
        for j in indexes[position + 1 :]:
            overlap, chance = _overlap(bases[i], bases[j])
            weight = min(active[i].energy, active[j].energy)
            pairs[(i, j)] = PairModule(inner_product(active[i], active[j]), overlap, chance, weight)
    energies = {index: f.energy for index, f in active.items()}
    total = sum(energies.values()) + 2.0 * sum(p.dot for p in pairs.values())
    return ModuleMeasure(
        info, MappingProxyType(energies), MappingProxyType(pairs), max(total, 0.0), base_energy
    )
