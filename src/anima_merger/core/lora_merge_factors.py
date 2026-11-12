"""The math of a LoRA merge on the factors of one module: concatenation and truncated SVD.

A contribution is a pair (down [r, in], up [out, r]) and a factor f = weight * alpha / rank, and
its update is dW = f * (up @ down). The merged module must give sum of dW over the contributions.

`concat_factors` puts the ranks side by side: up = [f1 * up1 | f2 * up2 | ...] and down = [down1;
down2; ...], so up @ down is exactly the sum (the sign and the scale are in `up`). Nothing is lost
and the rank is the sum of the ranks.

`svd_factors` reduces the sum to a rank without ever building the out x in matrix. With U = the
scaled ups side by side (out x R) and D = the downs one above the other (R x in), the sum is U @ D.
A reduced QR of U (U = Qu Ru) and of D^T (D^T = Qd Rd) gives U @ D = Qu (Ru Rd^T) Qd^T, and the
singular values of the small R x R core are those of the sum. The SVD of the core, Uc S Vc^T,
gives the best rank-N approximation: up = Qu Uc[:, :N] sqrt(S[:N]) and down =
sqrt(S[:N]) Vc^T[:N] Qd^T, the singular values shared evenly between the two matrices. The cost
is that of two QRs of tall matrices with R columns and an SVD of R x R.

Precision: the two QRs run in float32 (Householder QR is backward stable, and the factors are at
most float32 already); the core product and its SVD run in float64, because they are R x R and
cost nothing, and because the energies (squares of the singular values) must not lose the small
ones. The energy kept is sum(S[:N]^2) / sum(S^2): the share of ||dW||_F^2 the rank N holds.

With a rank rule (`core.lora_rank_rules`) the rank N is not known beforehand: `ruled_energy` takes
the singular values of the core (the float64 ones above), asks the rule and returns the rank with
the energy it keeps, without building the factors. The plan is then made with those ranks and the
writing builds the factors with `svd_factors` at the planned rank.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from anima_merger.core.lora_delta_errors import FLOAT32_ADVICE, InvalidDeltaValue
from anima_merger.core.lora_delta_shapes import check_factor_shapes
from anima_merger.core.lora_rank_rules import RankRule, choose_rank

Part = tuple[torch.Tensor, torch.Tensor, float]  # (down [r, in], up [out, r], factor)


@dataclass(frozen=True)
class SvdFactors:
    """The factors of an SVD merge and the energy they hold.

    `kept` and `total` are the sums of the squared singular values kept and in all, so the share
    kept is `kept / total` (`total` is ||sum of the updates||_F^2).
    """

    down: torch.Tensor
    up: torch.Tensor
    kept: float
    total: float


def _stack(parts: Sequence[Part]) -> tuple[torch.Tensor, torch.Tensor]:
    """(U [out, R], D [R, in]): the scaled ups side by side and the downs one above the other."""
    for down, up, _ in parts:
        check_factor_shapes(tuple(down.shape), tuple(up.shape))
    ups = [up.to(torch.float32) * factor for _, up, factor in parts]
    scaled = torch.cat(ups, dim=1)
    if not bool(torch.isfinite(scaled).all()):
        raise InvalidDeltaValue(f"a scaled factor is too large for float32. {FLOAT32_ADVICE}")
    return scaled, torch.cat([down.to(torch.float32) for down, _, _ in parts], dim=0)


def concat_factors(parts: Sequence[Part]) -> tuple[torch.Tensor, torch.Tensor]:
    """(down [sum r, in], up [out, sum r]) whose product is the sum of the updates; new tensors."""
    up, down = _stack(parts)
    return down, up


@dataclass(frozen=True)
class _Core:
    """U @ D = qu @ (uc * s) @ vh @ qd.T, with s in descending order."""

    qu: torch.Tensor
    qd: torch.Tensor
    uc: torch.Tensor
    s: torch.Tensor
    vh: torch.Tensor


def _core(up: torch.Tensor, down: torch.Tensor) -> _Core:
    qu, ru = torch.linalg.qr(up)
    qd, rd = torch.linalg.qr(down.T)
    uc, s, vh = torch.linalg.svd(ru.double() @ rd.double().T, full_matrices=False)
    return _Core(qu, qd, uc, s, vh)


def core_singular_values(down: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """The singular values (float64, descending) of `up @ down` without building the product:
    the two QRs in float32 and the SVD of the small core in float64, as in `svd_factors`."""
    return _core(up.to(torch.float32), down.to(torch.float32)).s


def core_left_basis(down: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(left singular vectors [out, m] and singular values [m]) of `up @ down`, both float64, the
    values descending: an orthonormal basis of the output directions the update uses, without
    building the product (the two QRs in float32 and the core in float64, as in `svd_factors`)."""
    core = _core(up.to(torch.float32), down.to(torch.float32))
    return core.qu.double() @ core.uc, core.s


def svd_factors(parts: Sequence[Part], rank: int) -> SvdFactors:
    """The best rank-`rank` factors of the sum of the updates (see the module text).

    `rank` must be at most min(sum of ranks, out, in), which the plan guarantees.
    """
    up, down = _stack(parts)
    return _truncate(_core(up, down), rank)


def _truncate(core: _Core, rank: int) -> SvdFactors:
    root = core.s[:rank].sqrt()
    new_up = core.qu @ (core.uc[:, :rank] * root).to(torch.float32)
    new_down = (root[:, None] * core.vh[:rank]).to(torch.float32) @ core.qd.T
    energy = core.s.square()
    return SvdFactors(new_down, new_up, float(energy[:rank].sum()), float(energy.sum()))


def _gram_energy(up: torch.Tensor, down: torch.Tensor) -> float:
    """||up @ down||_F^2 = sum(Gu * Gd), with the Gram matrices Gu = U^T U and Gd = D D^T (both
    R x R, in float64), without building the product."""
    up64, down64 = up.double(), down.double()
    return float(((up64.T @ up64) * (down64 @ down64.T)).sum())


def update_energy(
    parts: Sequence[Part], rank: int, *, truncated: bool
) -> tuple[float, float, float]:
    """(kept, total, reference): the squared norm of the sum of the updates that the rank keeps
    and that it has in all, and the sum of the squared norms of the updates of the parts.

    The reference is what `total` is measured against: a sum that cancels out has a total far
    below it, and what is "lost" there is rounding noise, not an update. The factors are not
    built. When the rank loses nothing (`truncated` False) the kept energy is the total, found
    with the Gram matrices (no QR); otherwise the singular values of the core give both.
    """
    up, down = _stack(parts)
    reference = sum(_gram_energy(u.to(torch.float32) * f, d) for d, u, f in parts)
    if truncated:
        energy = _core(up, down).s.square()
        return float(energy[:rank].sum()), float(energy.sum()), reference
    total = _gram_energy(up, down)
    return total, total, reference


@dataclass(frozen=True)
class RuledEnergy:
    """What `ruled_energy` found: the rank the rule gives and the energy it keeps.

    `kept` and `total` are as in `SvdFactors`; `reference` is as in `update_energy`.
    """

    rank: int
    kept: float
    total: float
    reference: float


def ruled_energy(parts: Sequence[Part], rule: RankRule, module_rank: int) -> RuledEnergy:
    """The rank `rule` gives to the sum of the updates and the energy kept at that rank; the
    factors are not built. `module_rank` is the most the module can hold (see `choose_rank`)."""
    up, down = _stack(parts)
    reference = sum(_gram_energy(u.to(torch.float32) * f, d) for d, u, f in parts)
    s = _core(up, down).s
    rank = choose_rank(rule, s.tolist(), module_rank)
    energy = s.square()
    return RuledEnergy(rank, float(energy[:rank].sum()), float(energy.sum()), reference)
