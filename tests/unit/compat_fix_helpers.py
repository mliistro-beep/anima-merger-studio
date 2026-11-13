"""Helpers of the conflict fix tests: two tiny LoRAs, a request, a run and a dense oracle.

The oracle builds the dense updates in float64 with the reference safetensors library
(`lora_merge_helpers.dense_updates`) and projects with a full SVD, so it shares no code with the
fix under test.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from anima_merger.core.compat_fix import LoraFixResult, run_compat_fix
from anima_merger.core.compat_fix_request import CompatFixRequest
from anima_merger.core.compat_fix_types import LoraFixReport
from anima_merger.core.io import read_header
from anima_merger.core.safety_types import Code
from tests.synthetic import TINY_DIMS, LoraModule, lora_modules
from tests.unit.compat_helpers import FactorFn, factors_lora, random_fn
from tests.unit.conversion_helpers import reference_tensors
from tests.unit.lora_merge_helpers import dense_updates

NEGLIGIBLE = 1e-6
# Modules a few hundred wide, as near to a real LoRA as a unit test can afford (real: 2048).
WIDE_DIMS = replace(TINY_DIMS, hidden=256, text=128, adaln=64)


def two_loras(
    folder: Path,
    reference: FactorFn | None = None,
    fix: FactorFn | None = None,
    **options: Any,
) -> tuple[Path, Path]:
    """A reference and a LoRA to fix (random rank 2 and rank 3 unless given)."""
    ref = factors_lora(folder, "ref.safetensors", reference or random_fn(1, rank=2), **options)
    fixed = factors_lora(folder, "fix.safetensors", fix or random_fn(2, rank=3), **options)
    return ref, fixed


def fix_request(reference: Path, fix: Path, **options: Any) -> CompatFixRequest:
    return CompatFixRequest(read_header(reference), read_header(fix), **options)


def run_fix(
    folder: Path,
    reference: Path,
    fix: Path,
    *,
    name: str = "out.safetensors",
    protected: Sequence[Path] = (),
    progress: Any = None,
    cancel: Any = None,
    **options: Any,
) -> tuple[LoraFixResult, Path]:
    dest = folder / name
    result = run_compat_fix(
        fix_request(reference, fix, **options),
        dest,
        protected=list(protected),
        progress=progress,
        cancel=cancel,
    )
    return result, dest


def tensors_of(path: Path) -> dict[str, torch.Tensor]:
    return dict(reference_tensors(path))


def projected(
    update: torch.Tensor, reference: torch.Tensor, amount: float, count: int | None, side: str
) -> torch.Tensor:
    """The oracle of the fix (dense, float64, full SVD of the reference). Input side:
    update @ (I - amount V V^T), V the top right singular vectors. Output side:
    (I - amount U U^T) @ update, U the top left singular vectors. `count` None means all."""
    u, s, vh = torch.linalg.svd(reference, full_matrices=False)
    kept = int((s > NEGLIGIBLE * s[0]).sum()) if float(s[0]) > 0 else 0
    kept = kept if count is None else min(kept, count)
    result: torch.Tensor
    if side == "input":
        v = vh[:kept].T
        result = update - amount * (update @ v) @ v.T
    else:
        left = u[:, :kept]
        result = update - amount * left @ (left.T @ update)
    return result


def changed_suffix(side: str) -> str:
    """The key ending of the matrices a side changes."""
    return ".lora_up.weight" if side == "output" else ".lora_down.weight"


def unchanged_suffix(side: str) -> str:
    return ".lora_down.weight" if side == "output" else ".lora_up.weight"


def wide_lora(
    folder: Path, name: str, fn: FactorFn, *, blocks: int = 2, alpha: float | None = None
) -> Path:
    """A LoRA of the first `blocks` blocks with WIDE_DIMS and the factors of `fn`."""
    from tests.unit.lora_analysis_helpers import write_factors

    modules = lora_modules(28, modules="standard", dims=WIDE_DIMS)
    chosen = [m for m in modules if 0 <= block_of(m.path) < blocks]
    return write_factors(folder / name, {m.path: (*fn(m), alpha) for m in chosen})


def shared_down_fn(
    up_seed: int, rank: int = 4, down_seed: int = 1, noise: float = 0.05
) -> FactorFn:
    """Factors of LoRAs trained from one initialisation: the `down` matrices are the same up to a
    little noise (the seed of the start), the `up` matrices depend on `up_seed`."""

    def make(module: LoraModule) -> tuple[torch.Tensor, torch.Tensor]:
        down, _ = random_fn(down_seed, rank)(module)
        _, up = random_fn(up_seed, rank)(module)
        wobble = random_fn(1000 + up_seed, rank)(module)[0]
        return down + noise * wobble, up

    return make


def dense(path: Path) -> Mapping[str, torch.Tensor]:
    return dense_updates(path, 28)


def block_of(module: str) -> int:
    """The block number of a module path `blocks.N...` (-1 outside the main blocks)."""
    parts = module.split(".")
    return int(parts[1]) if parts[0] == "blocks" else -1


def first_blocks(count: int) -> Callable[[LoraModule], bool]:
    """`only` of `factors_lora`: the modules of the first `count` blocks (keeps the tests small)."""
    return lambda module: 0 <= block_of(module.path) < count


def in_blocks(*numbers: int) -> Callable[[LoraModule], bool]:
    """`only` of `factors_lora`: the modules of these blocks."""
    return lambda module: block_of(module.path) in numbers


def codes(report: LoraFixReport) -> list[Code]:
    return [finding.code for finding in report.findings]


def finding_text(report: LoraFixReport, code: Code) -> str:
    (found,) = [f for f in report.findings if f.code is code]
    return str(found.message)


def inner(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a * b).sum())


def dense_remaining(
    fixed_before: Mapping[str, torch.Tensor],
    fixed_after: Mapping[str, torch.Tensor],
    select: Callable[[str], bool],
) -> float:
    """sum of ||dW'||^2 over sum of ||dW||^2 on the modules `select` accepts (dense, float64)."""
    before = sum(float((fixed_before[m] ** 2).sum()) for m in fixed_before if select(m))
    after = sum(float((fixed_after[m] ** 2).sum()) for m in fixed_before if select(m))
    return after / before


def lora_with_extras(folder: Path, name: str, seed: int, *, blocks: int = 2) -> Path:
    """A LoRA with the modules of the first `blocks` blocks and four outside the main blocks."""
    from tests.synthetic import lora_modules
    from tests.unit.lora_analysis_helpers import EXTRAS, random_factors, write_factors

    paths = [m.path for m in lora_modules(blocks, modules="standard")] + list(EXTRAS)
    return write_factors(
        folder / name,
        {p: (*random_factors(p, 2, seed + i, 0.3), None) for i, p in enumerate(paths)},
    )
