"""Helpers of the compatibility tests: tiny LoRAs with chosen factors, a run, and a dense oracle.

The oracle builds the dense updates (float64, from `lora_merge_helpers.dense_updates`, which reads
the files with the reference safetensors library) and measures cosine, overlap and strength with
full matrices and full SVDs, so it shares no code with the check under test.
"""

import math
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from anima_merger.core.compat import check_compatibility
from anima_merger.core.compat_request import CompatRequest
from anima_merger.core.compat_types import CompatReport, PairResult
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_merge_request import MergeEntry
from tests.synthetic import LoraModule, lora_modules
from tests.unit.lora_analysis_helpers import write_factors
from tests.unit.lora_merge_helpers import dense_updates, entry

Factors = tuple[torch.Tensor, torch.Tensor]
FactorFn = Callable[[LoraModule], Factors]
NINETY = 0.9


def random_fn(seed: int, rank: int = 2, scale: float = 0.3) -> FactorFn:
    """Random factors that depend on the seed and on the module path only."""

    def make(module: LoraModule) -> Factors:
        generator = torch.Generator().manual_seed(
            seed * 1_000_003 + zlib.crc32(module.path.encode())
        )
        down = scale * torch.randn(rank, module.in_dim, generator=generator)
        up = scale * torch.randn(module.out_dim, rank, generator=generator)
        return down, up

    return make


def pattern_fn(
    rows: Sequence[int], cols: Sequence[int], values: Sequence[float] = (1.0, 1.0)
) -> FactorFn:
    """up has a 1 at (rows[i], i) and down has values[i] at (i, cols[i])."""

    def make(module: LoraModule) -> Factors:
        rank = len(rows)
        up = torch.zeros(module.out_dim, rank)
        down = torch.zeros(rank, module.in_dim)
        for i in range(rank):
            up[rows[i], i] = 1.0
            down[i, cols[i]] = values[i]
        return down, up

    return make


def negated(fn: FactorFn) -> FactorFn:
    def make(module: LoraModule) -> Factors:
        down, up = fn(module)
        return down, -up

    return make


def factors_lora(
    folder: Path,
    name: str,
    fn: FactorFn,
    *,
    blocks: int = 28,
    modules: str = "standard",
    only: Callable[[LoraModule], bool] | None = None,
    text_encoder: bool = False,
    alpha: float | None = None,
    fmt: str = "kohya",
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """A LoRA whose module factors come from `fn`; `only` keeps the modules it accepts."""
    chosen = [
        m
        for m in lora_modules(
            blocks,
            modules=modules,  # type: ignore[arg-type]
            text_encoder=text_encoder,
        )
        if only is None or only(m)
    ]
    factors = {m.path: (*fn(m), alpha) for m in chosen}
    return write_factors(folder / name, factors, fmt=fmt, metadata=metadata)


def run(
    entries: Sequence[MergeEntry],
    *,
    base: SafetensorsHeader | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> CompatReport:
    return check_compatibility(
        CompatRequest(tuple(entries), base), progress=progress, cancel=cancel
    )


def run_paths(*paths: Path, strengths: Sequence[float] | None = None) -> CompatReport:
    given = strengths or [1.0] * len(paths)
    return run([entry(p, s) for p, s in zip(paths, given, strict=True)])


def only_pair(report: CompatReport) -> PairResult:
    assert len(report.pairs) == 1
    return report.pairs[0]


@dataclass(frozen=True)
class Oracle:
    cosine: float
    overlap: float
    chance: float
    ratio: float


def dense_for(path: Path, strength: float) -> dict[str, torch.Tensor]:
    return {k: strength * v for k, v in dense_updates(path).items()}


def _rank_for(values: torch.Tensor, fraction: float = NINETY) -> int:
    energy = values.square()
    cumulative = torch.cumsum(energy, 0) / energy.sum()
    return min(int((cumulative < fraction * (1 - 1e-9)).sum()) + 1, int(values.numel()))


def oracle(
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
    select: Callable[[str], bool] = lambda _path: True,
) -> Oracle:
    """Cosine, overlap, chance and strength ratio from dense updates, on the modules selected."""
    dot = ea = eb = 0.0
    weight_sum = overlap_sum = chance_sum = 0.0
    sum_energy = a_all = b_all = 0.0
    for path in sorted(set(a) | set(b)):
        if not select(path):
            continue
        x, y = a.get(path), b.get(path)
        ex = float((x * x).sum()) if x is not None else 0.0
        ey = float((y * y).sum()) if y is not None else 0.0
        a_all, b_all = a_all + ex, b_all + ey
        if x is None or y is None:
            sum_energy += ex + ey
            continue
        d = float((x * y).sum())
        dot, ea, eb = dot + d, ea + ex, eb + ey
        sum_energy += ex + ey + 2 * d
        if ex > 0 and ey > 0:
            ux, sx, _ = torch.linalg.svd(x, full_matrices=False)
            uy, sy, _ = torch.linalg.svd(y, full_matrices=False)
            kx, ky = _rank_for(sx), _rank_for(sy)
            ov = float((ux[:, :kx].T @ uy[:, :ky]).square().sum()) / min(kx, ky)
            w = min(ex, ey)
            weight_sum += w
            overlap_sum += w * ov
            chance_sum += w * max(kx, ky) / x.shape[0]
    return Oracle(
        cosine=dot / math.sqrt(ea * eb),
        overlap=overlap_sum / weight_sum,
        chance=chance_sum / weight_sum,
        ratio=math.sqrt(sum_energy) / max(math.sqrt(a_all), math.sqrt(b_all)),
    )


def in_block(block: int) -> Callable[[str], bool]:
    return lambda path: path.startswith(f"blocks.{block}.")


def in_component(name: str) -> Callable[[str], bool]:
    return lambda path: path.startswith("blocks.") and f".{name}." in path
