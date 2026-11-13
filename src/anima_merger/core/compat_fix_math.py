"""The math of the conflict fix on the factors of one module (needs torch).

A module of a LoRA is dW = s * up @ down with down [r, n] and up [m, r]. The fix removes from the
update of the LoRA to fix the part it has in common with the update of the reference, on one of
two SIDES (`CompatFixRequest.side`):

- OUTPUT (the default): dW_fix' = (I - t * U U^T) @ dW_fix, with t the amount, 0 to 1, and the
  columns of U [m, k] the top-k LEFT singular vectors of the update of the reference. Since
  dW_fix = s * up @ down, only `up` changes: up' = up - t * U (U^T up).
- INPUT (the projection of the paper, NP-LoRA arXiv 2511.11051): dW_fix' = dW_fix @ (I - t V V^T),
  with the columns of V [n, k] the top-k RIGHT singular vectors of the reference. Only `down`
  changes: down' = down - t * (down @ V) @ V^T.

Both leave rank, alpha, shapes and the other matrix as they are. With t = 1 and every direction
<dW_fix', dW_ref> = 0 (the Frobenius inner product, so the cosine of the pair is 0) on either
side. The projectors are idempotent, so fixing twice gives what fixing once gives. The input side
is the special case of Gram-Schmidt on the `down` matrices only when `up` has full rank; in
general it is a projection of the input rows of the update, whatever `up` is.

The directions come from the factors alone (the m x n matrices are never built): with the QR of
up_ref = Qu Ru and of down_ref^T = Qd Rd, and the SVD of the small core Ru Rd^T = Uc S Wc^T, the
update is s (Qu Uc) S (Qd Wc)^T, so U = Qu Uc, V = Qd Wc and the singular values are |s| S. The
input side takes the SVD of up_ref @ Rd^T instead, with the same result for V. Everything runs in
float64: the factors are small, and the result must be orthogonal to well below the float32
rounding of the numbers that are written. A direction whose singular value is at most
`NEGLIGIBLE_DIRECTION` of the strongest one is not a direction (see `core.compat_fix_thresholds`);
a reference module with no update has none and projects nothing.

`input_sharing` measures, with the same V, how much of the `down` matrix of the LoRA to fix lies
inside the input directions of the reference: it is what the "same initialisation" warning needs.
"""

import torch

from anima_merger.core.compat_fix_state import InputSharing
from anima_merger.core.compat_fix_thresholds import NEGLIGIBLE_DIRECTION, NO_AMOUNT


def _kept(singular: torch.Tensor, count: int | None) -> int:
    """How many directions of the update count: those above the negligible share of the
    strongest, at most `count` (None: no limit)."""
    strongest = float(singular[0]) if singular.numel() else 0.0
    if strongest <= 0.0:
        return 0
    kept = int((singular > NEGLIGIBLE_DIRECTION * strongest).sum())
    return kept if count is None else min(kept, count)


def reference_directions(down: torch.Tensor, up: torch.Tensor, count: int | None) -> torch.Tensor:
    """V [n, k] (float64, orthonormal columns): the `count` strongest right singular directions
    of `up @ down`, or all of them when `count` is None or above their number; k is 0 for an
    update with no direction (zero factors)."""
    q, r = torch.linalg.qr(down.double().T)
    _, s, wh = torch.linalg.svd(up.double() @ r.T, full_matrices=False)  # only the right side
    kept = _kept(s, count)
    if kept == 0:
        return torch.zeros(down.shape[1], 0, dtype=torch.float64)
    directions: torch.Tensor = q @ wh[:kept].T
    return directions


def reference_output_directions(
    down: torch.Tensor, up: torch.Tensor, count: int | None
) -> torch.Tensor:
    """U [m, k] (float64, orthonormal columns): the `count` strongest LEFT singular directions of
    `up @ down` (the output directions the update writes into), or all of them when `count` is
    None or above their number; k is 0 for an update with no direction (zero factors)."""
    qu, ru = torch.linalg.qr(up.double())
    _, rd = torch.linalg.qr(down.double().T)
    uc, s, _ = torch.linalg.svd(ru @ rd.T, full_matrices=False)  # only the left side
    kept = _kept(s, count)
    if kept == 0:
        return torch.zeros(up.shape[0], 0, dtype=torch.float64)
    directions: torch.Tensor = qu @ uc[:, :kept]
    return directions


def project_down(down: torch.Tensor, directions: torch.Tensor, amount: float) -> torch.Tensor:
    """down - amount * (down @ V) @ V^T as a new float32 tensor; `down` is not changed. With no
    direction or an amount of 0 the values are those of `down`."""
    if directions.shape[1] == 0 or amount == NO_AMOUNT:
        return down.to(torch.float32, copy=True)
    values = down.double()
    return (values - amount * (values @ directions) @ directions.T).to(torch.float32)


def project_up(up: torch.Tensor, directions: torch.Tensor, amount: float) -> torch.Tensor:
    """up - amount * U (U^T up) as a new float32 tensor; `up` is not changed. With no direction
    or an amount of 0 the values are those of `up`."""
    if directions.shape[1] == 0 or amount == NO_AMOUNT:
        return up.to(torch.float32, copy=True)
    values = up.double()
    return (values - amount * directions @ (directions.T @ values)).to(torch.float32)


def input_sharing(down: torch.Tensor, directions: torch.Tensor) -> InputSharing:
    """The energy of `down` inside the span of V, in all, and by chance (see `InputSharing`)."""
    values = down.double()
    total = float(values.square().sum())
    count = directions.shape[1]
    if count == 0:
        return InputSharing(0.0, total, 0.0)
    shared = float((values @ directions).square().sum())
    return InputSharing(shared, total, total * count / down.shape[1])
