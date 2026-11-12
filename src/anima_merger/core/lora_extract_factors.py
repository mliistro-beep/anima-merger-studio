"""The math of one extracted module: the best low-rank approximation of `B - A` and its energy.

For a module with weights `A` (base) and `B` (tuned) the difference is `D = B - A`, a float32
matrix [out, in]. The LoRA holds `up @ down` close to `D`, at a rank the rank rule sets.

`decompose` finds the largest singular values of `D` with their vectors:

- when `cap + OVERSAMPLE` reaches the smaller side of the matrix, with the exact SVD in float64
  (`torch.linalg.svd`): the whole spectrum, so the result is the best approximation (Eckart and
  Young);
- otherwise with the randomized range finder of Halko, Martinsson and Tropp ("Finding structure
  with randomness", SIAM Review 2011, algorithm 4.4 with power iterations): a Gaussian sketch of
  `cap + OVERSAMPLE` columns, `POWER_ITERATIONS` rounds of `D @ D^T` with a QR in between, then the
  exact SVD of the small projected matrix `Q^T D`. It is what `torch.svd_lowrank` does, written
  here with a private seeded generator instead of the global one, so that two runs give the same
  bytes (best effort: the BLAS of another machine may round differently) and no other code (or
  thread) sees its random numbers. The oversample is the 10 the authors suggest (5 to 10 extra
  columns) and the power iterations are 4 (`torch.svd_lowrank` uses 2).

  Measured on four modules of a real pair (Anima base v1.0 against aesthetic v1.1, whose
  differences have a nearly flat spectrum, the hard case), at rank 4 and 32: with 2 iterations the
  squared error of the randomized matrix is 1.0005 to 1.011 times that of the best rank-r one, but
  the share of energy kept can be well below the best one's (0.0083 against 0.0103 of the total at
  rank 4 on one module); with 4 iterations it is 0.0097 and with 6 it is 0.0101. In the worst
  case, pure noise (a perfectly flat spectrum), the share kept is about 0.82 of the optimal one at
  2 iterations and 0.90 at 4 (figures from a test on noise matrices). Each iteration costs one more
  product with the matrix and its transpose. The numbers reported are always those of the matrix
  written, never the ones of the best rank-r.

The energy of `D` is its squared Frobenius norm, computed exactly from the matrix in float64
whatever the path. What the LoRA keeps at rank r, `kept(r)`, is the squared norm of the matrix it
holds, the sum of the r largest squared singular values found. The randomized factors are the
exact projection of `D` on the span of the vectors kept, so the energy not kept is exactly
`total - kept(r)`: the share reported is true for the file written, and it can only be a little
lower than what the best rank-r approximation would keep.

A rank rule picks the rank from the values found. `sv_ratio` needs only the top ones. `sv_fro`
is measured against the exact total energy, not against the values found (their sum is smaller on
the randomized path, which would stop too early): the energy the values do not show is added to
the list as one more value. The rules that need the whole spectrum (`sv_cumulative`, `sv_knee`)
are refused by the request (see `core.lora_extract_request`). The cap of a module (the most rank
it may get: the rule's maximum limited by its size) sets the size of the sketch, and the second
pass of a run uses the same cap, so both passes see the same numbers.
"""

import math
from dataclasses import dataclass
from typing import Final

import torch

from anima_merger.core.lora_delta_errors import FLOAT32_ADVICE, InvalidDeltaValue
from anima_merger.core.lora_rank_rules import RankMethod, RankRule, choose_rank

OVERSAMPLE: Final = 10
POWER_ITERATIONS: Final = 4
SEED: Final = 20260612  # fixed: the extraction of the same pair always gives the same bytes


@dataclass(frozen=True)
class Decomposition:
    """The largest singular values of a difference, their vectors and its energy.

    `u` [out, k], `s` [k] (float64, descending) and `vh` [k, in] are the factors of the singular
    value decomposition truncated to k values; `total` is `||D||_F^2` (float64, exact);
    `exact` says whether the whole spectrum was found; `cap` is the cap the sketch was sized for.
    """

    u: torch.Tensor
    s: torch.Tensor
    vh: torch.Tensor
    total: float
    exact: bool
    cap: int

    def kept(self, rank: int) -> float:
        """The squared norm of the best rank-`rank` matrix of these values."""
        return float(self.s[:rank].square().sum())


def uses_exact_svd(cap: int, shape: tuple[int, ...]) -> bool:
    """True when a module of this shape and cap is solved with the exact SVD."""
    return cap + OVERSAMPLE >= min(shape)


def decompose(delta: torch.Tensor, cap: int) -> Decomposition:
    """The singular value decomposition of `delta`, enough of it for a rank up to `cap`.

    The matrix is divided by its largest absolute value before the sketch (a difference of 1e37
    would overflow the float32 products) and the singular values are multiplied back; the vectors
    do not change. InvalidDeltaValue if a value is not finite.
    """
    total = float(torch.linalg.vector_norm(delta.reshape(-1), dtype=torch.float64) ** 2)
    scale = float(delta.abs().max())
    if not math.isfinite(scale):
        raise InvalidDeltaValue(
            f"the difference of a weight is not a finite number. {FLOAT32_ADVICE}"
        )
    work = delta / scale if scale > 0.0 else delta
    if uses_exact_svd(cap, tuple(delta.shape)):
        u, s, vh = torch.linalg.svd(delta.double(), full_matrices=False)  # float64 needs no scale
        found = Decomposition(u.float(), s, vh.float(), total, True, cap)
    else:
        basis = _range_basis(work, cap + OVERSAMPLE)
        small_u, s, vh = torch.linalg.svd((basis.T @ work).to(torch.float64), full_matrices=False)
        found = Decomposition(basis @ small_u.float(), s * scale, vh.float(), total, False, cap)
    return found


def _range_basis(delta: torch.Tensor, sketch: int) -> torch.Tensor:
    """An orthonormal [out, sketch] basis of the range of `delta` (the randomized range finder)."""
    generator = torch.Generator().manual_seed(SEED)
    omega = torch.randn(delta.shape[1], sketch, generator=generator)
    basis = delta @ omega
    for _ in range(POWER_ITERATIONS):
        basis = torch.linalg.qr(basis).Q
        back = torch.linalg.qr(delta.T @ basis).Q
        basis = delta @ back
    final: torch.Tensor = torch.linalg.qr(basis).Q
    return final


def pick_rank(rule: RankRule, found: Decomposition, cap: int) -> int:
    """The rank `rule` gives to the module: at most `cap`, at least 1.

    A fixed rule gives the cap and looks at no value. `sv_fro` is measured against the exact
    energy (see the module text).
    """
    values = found.s.tolist()
    if rule.method is RankMethod.SV_FRO and not found.exact:
        rest = max(found.total - float(found.s.square().sum()), 0.0)
        values.append(math.sqrt(rest))
    return choose_rank(rule, values, cap)


def make_factors(found: Decomposition, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(down [rank, in], up [out, rank]) with the singular values shared evenly: new float32
    tensors whose product is the best rank-`rank` matrix of the values found."""
    root = found.s[:rank].sqrt().float()
    return root[:, None] * found.vh[:rank], found.u[:, :rank] * root
