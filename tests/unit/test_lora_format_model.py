"""LoraModule refuses values that no real file can hold."""

import math
from dataclasses import replace

import pytest

from anima_merger.core.arch import GENERATIONS, LoraTarget, build_profile
from anima_merger.core.lora_format import LoraModule

TARGET: LoraTarget = build_profile(GENERATIONS[28]).lora_targets["blocks.0.self_attn.q_proj"]


def module(rank: int = 4, alpha: float = 2.0) -> LoraModule:
    return LoraModule(TARGET, "down", "up", "alpha", rank, alpha, "tensor")


def test_scale_is_alpha_over_rank() -> None:
    assert module(rank=4, alpha=2.0).scale == 0.5


def test_alpha_zero_is_valid() -> None:
    assert module(alpha=0.0).scale == 0.0


@pytest.mark.parametrize("rank", [0, -1])
def test_rank_below_one_is_refused(rank: int) -> None:
    with pytest.raises(ValueError, match="rank"):
        module(rank=rank)


@pytest.mark.parametrize("alpha", [-0.5, math.nan, math.inf, -math.inf])
def test_alpha_negative_or_not_finite_is_refused(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        module(alpha=alpha)


def test_replace_validates_again() -> None:
    with pytest.raises(ValueError, match="rank"):
        replace(module(), rank=0)
