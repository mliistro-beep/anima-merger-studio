"""The samplers on Gaussian data, where the exact denoiser is known.

With x0 ~ N(mean, std^2) per element and x_t = (1 - sigma) x0 + sigma noise, the best denoiser
is E[x0 | x_t]; a correct sampler then turns pure noise into N(mean, std^2).
"""

import pytest
import torch

from anima_merger.preview.samplers import (
    comfy_noise_generator,
    denoiser_from_velocity,
    er_sde,
    euler,
    flow_sigmas,
    offset_first_sigma,
)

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
    generator = comfy_noise_generator(seed, CPU)
    return er_sde(exact_denoiser, noise(seed), sigmas, generator, flow_shift=FLOW_SHIFT)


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
    first = er_sde(
        exact_denoiser,
        noise(0),
        sigmas,
        torch.Generator().manual_seed(1),
        s_noise=0,
        flow_shift=FLOW_SHIFT,
    )
    second = er_sde(
        exact_denoiser,
        noise(0),
        sigmas,
        torch.Generator().manual_seed(2),
        s_noise=0,
        flow_shift=FLOW_SHIFT,
    )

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

    out = er_sde(
        exact_denoiser, start, sigmas, torch.Generator().manual_seed(1), flow_shift=FLOW_SHIFT
    )

    assert out.mean().item() == pytest.approx(MEAN, abs=0.01)
    assert out.std().item() == pytest.approx(STD, rel=0.05)


@pytest.mark.parametrize(
    ("flow_shift", "expected"), [(3.0, 3 * 0.9999 / (1 + 2 * 0.9999)), (1.0, 0.9999)]
)
def test_the_first_sigma_is_the_one_of_comfyui(flow_shift: float, expected: float) -> None:
    sigmas = torch.tensor([1.0, 0.5, 0.0])

    offset = offset_first_sigma(sigmas, flow_shift)

    assert offset[0].item() == pytest.approx(expected, abs=1e-6)
    assert offset[1:].tolist() == [0.5, 0.0]
    assert sigmas[0].item() == 1.0  # the schedule given is not changed


@pytest.mark.parametrize("values", [[0.9, 0.5, 0.0], [1.0]])
def test_a_schedule_below_one_or_of_one_sigma_is_kept(values: list[float]) -> None:
    sigmas = torch.tensor(values)

    assert torch.equal(offset_first_sigma(sigmas, FLOW_SHIFT), sigmas)


def test_the_step_noise_on_the_cpu_starts_at_the_seed_after_as_in_comfyui() -> None:
    drawn = torch.randn(8, generator=comfy_noise_generator(7, CPU))

    assert torch.equal(drawn, torch.randn(8, generator=torch.Generator().manual_seed(8)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_the_step_noise_on_the_gpu_starts_at_the_seed_as_in_comfyui() -> None:
    cuda = torch.device("cuda")

    drawn = torch.randn(8, generator=comfy_noise_generator(7, cuda), device=cuda)

    expected = torch.Generator(device=cuda).manual_seed(7)
    assert torch.equal(drawn, torch.randn(8, generator=expected, device=cuda))


def test_the_step_noise_is_drawn_on_the_device_of_its_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    devices = []
    real = torch.randn

    def randn(*args: object, **more: object) -> torch.Tensor:
        devices.append(more.get("device"))
        return real(*args, **more)  # type: ignore[call-overload,no-any-return]

    start = noise(0)
    monkeypatch.setattr(torch, "randn", randn)
    generator = comfy_noise_generator(1, CPU)
    er_sde(exact_denoiser, start, flow_sigmas(3, FLOW_SHIFT, CPU), generator, flow_shift=FLOW_SHIFT)

    assert devices == [generator.device] * 2  # the last step adds no noise


@pytest.mark.parametrize("steps", [1, 25, 28, 30, 128, 200])
def test_the_schedule_is_the_simple_one_of_comfyui(steps: int) -> None:
    times = torch.arange(1, 1001) / 1000  # ComfyUI's table of 1000 sigmas
    table = FLOW_SHIFT * times / (1 + (FLOW_SHIFT - 1) * times)
    expected = [float(table[-(1 + int(x * (1000 / steps)))]) for x in range(steps)] + [0.0]

    assert flow_sigmas(steps, FLOW_SHIFT, CPU).tolist() == pytest.approx(expected, abs=1e-6)


def test_every_schedule_starts_at_one_so_that_the_offset_is_never_skipped() -> None:
    shifts = [n / 100 for n in range(1, 2001)]

    assert all(flow_sigmas(5, shift, CPU)[0].item() == 1.0 for shift in shifts)
