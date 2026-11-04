"""Seeded random tensors for the tests of core.methods."""

import math

import torch


def rand(*shape: int, seed: int = 0, scale: float = 1.0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator) * scale


def bits(tensor: torch.Tensor) -> list[int]:
    """The raw bits of a float32 tensor: tells -0.0 from 0.0, which torch.equal cannot."""
    return [int(v) for v in tensor.reshape(-1).view(torch.int32)]


def tricky() -> torch.Tensor:
    """-0.0, +0.0, the smallest subnormals, an ordinary value and the largest finite float32."""
    return torch.tensor([-0.0, 0.0, 1e-45, -1e-45, 1.5, 3.4028234e38])


def poisoned() -> torch.Tensor:
    """A tensor with infinities and NaN, to prove a weight of 0 never reads the other inputs."""
    return torch.tensor([math.inf, -math.inf, math.nan, 3e38, -3e38, 0.0])
