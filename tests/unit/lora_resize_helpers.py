"""Helpers of the LoRA resize tests: a request, a run, the expected truncated updates."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from anima_merger.core.io import read_header
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.lora_resize import LoraResizeRequest, LoraResizeResult, resize_lora


def fixed(rank: int) -> RankRule:
    return RankRule(RankMethod.FIXED, None, rank)


def sv_fro(param: float, max_rank: int = 64) -> RankRule:
    return RankRule(RankMethod.SV_FRO, param, max_rank)


def resize_request(source: Path, rule: RankRule, **options: Any) -> LoraResizeRequest:
    return LoraResizeRequest(read_header(source), rule, **options)


def resize(
    folder: Path,
    source: Path,
    rule: RankRule,
    *,
    name: str = "out.safetensors",
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    protected: Sequence[Path] = (),
    **options: Any,
) -> tuple[LoraResizeResult, Path]:
    dest = folder / name
    result = resize_lora(
        resize_request(source, rule, **options),
        dest,
        protected=list(protected),
        progress=progress,
        cancel=cancel,
    )
    return result, dest


def truncated(update: torch.Tensor, rank: int) -> torch.Tensor:
    """The best rank-`rank` approximation of a dense update (Eckart-Young), in float64."""
    u, s, vh = torch.linalg.svd(update)
    best: torch.Tensor = (u[:, :rank] * s[:rank]) @ vh[:rank]
    return best


def max_error(got: torch.Tensor, want: torch.Tensor) -> float:
    """The largest difference, relative to the largest value of `want`."""
    return float((got - want).abs().max()) / max(float(want.abs().max()), 1e-12)
