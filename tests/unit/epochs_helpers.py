"""Helpers of the epoch comparison tests: epochs of one synthetic training and a dense oracle."""

import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch

from anima_merger.core.compat_epochs import compare_epochs
from anima_merger.core.compat_epochs_request import EpochsRequest
from anima_merger.core.compat_epochs_types import EpochsReport
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_merge_request import MergeEntry
from tests.synthetic import LoraModule
from tests.unit.compat_helpers import FactorFn, dense_for, factors_lora, random_fn
from tests.unit.lora_merge_helpers import entry


def scaled(fn: FactorFn, factor: float, where: Callable[[str], bool] = lambda _p: True) -> FactorFn:
    """The factors of `fn` with `up` times `factor` in the modules `where` accepts."""

    def make(module: LoraModule) -> tuple[torch.Tensor, torch.Tensor]:
        down, up = fn(module)
        return (down, up * factor) if where(module.path) else (down, up)

    return make


def mix(seed_a: int, seed_b: int, a: float, b: float) -> FactorFn:
    """Rank 2: a * (random direction A) + b * (random direction B)."""
    fa, fb = random_fn(seed_a, rank=1), random_fn(seed_b, rank=1)

    def make(module: LoraModule) -> tuple[torch.Tensor, torch.Tensor]:
        (da, ua), (db, ub) = fa(module), fb(module)
        return torch.cat([da, db], 0), torch.cat([a * ua, b * ub], 1)

    return make


def write_epochs(
    folder: Path,
    fns: Sequence[FactorFn],
    *,
    steps: Sequence[int | None] | None = None,
    output_name: str = "run",
    session: str | None = "s1",
    only: Callable[[LoraModule], bool] | None = None,
    blocks: int = 28,
) -> list[Path]:
    """Epoch files `run-000001.safetensors` ... and the final `run.safetensors`, in epoch order."""
    count = len(fns)
    paths = []
    for index, fn in enumerate(fns, start=1):
        name = (
            f"{output_name}.safetensors"
            if index == count
            else f"{output_name}-{index:06d}.safetensors"
        )
        meta = {
            "ss_epoch": str(index),
            "ss_num_epochs": str(count),
            "ss_output_name": output_name,
        }
        if steps is not None and steps[index - 1] is not None:
            meta["ss_steps"] = str(steps[index - 1])
        if session is not None:
            meta["ss_session_id"] = session
        paths.append(factors_lora(folder, name, fn, only=only, metadata=meta, blocks=blocks))
    return paths


def entries_of(paths: Sequence[Path], strength: float = 1.0) -> list[MergeEntry]:
    return [entry(p, strength) for p in paths]


def compare(
    entries: Sequence[MergeEntry],
    *,
    base: SafetensorsHeader | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> EpochsReport:
    return compare_epochs(EpochsRequest(tuple(entries), base), progress=progress, cancel=cancel)


def coefficient_epochs(
    folder: Path, coefficients: Sequence[float], **options: object
) -> list[Path]:
    """Epochs with the same direction and norms in the proportion of `coefficients`."""
    return write_epochs(folder, [scaled(random_fn(1), c) for c in coefficients], **options)  # type: ignore[arg-type]


def norm(
    dense: Mapping[str, torch.Tensor], select: Callable[[str], bool] = lambda _p: True
) -> float:
    return math.sqrt(sum(float(v.square().sum()) for k, v in dense.items() if select(k)))


def dot(
    a: Mapping[str, torch.Tensor],
    b: Mapping[str, torch.Tensor],
    select: Callable[[str], bool] = lambda _p: True,
) -> float:
    return sum(float((a[k] * b[k]).sum()) for k in a if k in b and select(k))


def dense_epochs(paths: Sequence[Path]) -> list[dict[str, torch.Tensor]]:
    return [dense_for(p, 1.0) for p in paths]
