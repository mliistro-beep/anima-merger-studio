"""The samplers on Gaussian data, where the exact denoiser is known.

With x0 ~ N(mean, std^2) per element and x_t = (1 - sigma) x0 + sigma noise, the best denoiser
is E[x0 | x_t]; a correct sampler then turns pure noise into N(mean, std^2).
"""

import pytest
import torch

from anima_merger.preview.samplers import denoiser_from_velocity, er_sde, euler, flow_sigmas

MEAN, STD = 0.3, 0.5
ELEMENTS = 200_000
STEPS = 25
FLOW_SHIFT = 3.0
CPU = torch.device("cpu")


def exact_denoiser(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    alpha = 1 - sigma
    gain = alpha * STD**2 / (alpha**2 * STD**2 + sigma**2)
    return MEAN + gain * (x - alpha * MEAN)


def exact_velocity(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return (x - exact_denoiser(x, sigma)) / sigma


def noise(seed: int) -> torch.Tensor:
    return torch.randn(ELEMENTS, generator=torch.Generator().manual_seed(seed))


def sampled_with_er_sde(seed: int) -> torch.Tensor:
    sigmas = flow_sigmas(STEPS, FLOW_SHIFT, CPU)
    return er_sde(exact_denoiser, noise(seed), sigmas, torch.Generator().manual_seed(seed + 1))


def test_the_schedule_goes_from_one_to_zero_and_the_shift_keeps_it_high_longer() -> None:
    plain = flow_sigmas(4, 1.0, CPU)
    shifted = flow_sigmas(4, 3.0, CPU)

    assert plain.tolist() == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0])
    assert (shifted[0].item(), shifted[-1].item()) == (1.0, 0.0)
    assert shifted[2].item() == pytest.approx(0.75)
    assert bool((shifted[1:-1] > plain[1:-1]).all())


def test_er_sde_turns_noise_into_the_data_distribution() -> None:
    out = sampled_with_er_sde(0)

    assert out.mean().item() == pytest.approx(MEAN, abs=0.01)
    assert out.std().item() == pytest.approx(STD, rel=0.05)


def test_euler_turns_noise_into_the_data_distribution_a_bit_under_its_spread() -> None:
    out = euler(exact_velocity, noise(0), flow_sigmas(STEPS, FLOW_SHIFT, CPU))

    assert out.mean().item() == pytest.approx(MEAN, abs=0.01)
    assert out.std().item() == pytest.approx(STD, rel=0.15)
    assert out.std().item() < sampled_with_er_sde(0).std().item()


def test_er_sde_gives_the_same_result_for_a_seed_and_another_for_another() -> None:
    assert torch.equal(sampled_with_er_sde(1), sampled_with_er_sde(1))
    assert not torch.equal(sampled_with_er_sde(1), sampled_with_er_sde(2))


def test_er_sde_without_added_noise_does_not_use_the_generator() -> None:
    sigmas = flow_sigmas(STEPS, FLOW_SHIFT, CPU)
    first = er_sde(exact_denoiser, noise(0), sigmas, torch.Generator().manual_seed(1), s_noise=0)
    second = er_sde(exact_denoiser, noise(0), sigmas, torch.Generator().manual_seed(2), s_noise=0)

    assert torch.equal(first, second)


def test_a_velocity_is_turned_into_its_denoiser() -> None:
    x, sigma = noise(0) * 0.5, torch.tensor(0.5)

    wrapped = denoiser_from_velocity(exact_velocity)(x, sigma)

    assert (wrapped - exact_denoiser(x, sigma)).abs().max().item() < 1e-5


def test_er_sde_accepts_a_schedule_that_starts_below_one() -> None:
    sigmas = flow_sigmas(STEPS, FLOW_SHIFT, CPU)[1:]
    start = (
        MEAN * (1 - sigmas[0]) + noise(0) * ((1 - sigmas[0]) ** 2 * STD**2 + sigmas[0] ** 2).sqrt()
    )

    out = er_sde(exact_denoiser, start, sigmas, torch.Generator().manual_seed(1))

    assert out.mean().item() == pytest.approx(MEAN, abs=0.01)
    assert out.std().item() == pytest.approx(STD, rel=0.05)
