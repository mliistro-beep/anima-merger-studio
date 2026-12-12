"""Fit image generation to the GPU memory instead of refusing it.

Generation profiles go from the fastest to the lightest; the generation script starts with the
first one that fits the free memory (profile_choice.py, with these estimates) and falls back to
the next ones on out-of-memory. Each image is made by its own process that loads the text
encoder, the DiT and the VAE one at a time, so the peak is the largest phase.

The figures are PyTorch's reserved memory per phase, measured by Anima LoRA Studio with the same
script on an RTX 3060 (Anima DiT 2B with 28 blocks, Qwen3 0.6B, Qwen-Image VAE; 2026-10-27),
rounded up. The VAE decode is the largest phase unless it is tiled: its activations grow with
the whole image, while tiles keep them to 256 px squares at little cost in time. The image is
never made smaller to fit.

For the generations with more blocks the weights of the DiT are taken in proportion to the
block count (almost all its weights are in the blocks). Measured with the standard profile: 6.6 GB
of GPU memory with 40 blocks against 5.7 GB with 28 (M3.0, 2026-11-14), and 7.4 GB with 52 blocks
at 832x1216, where the estimate says 7.9 GB (M5a, 2026-12-12).

The system RAM is how much the available RAM of the computer drops during the run. With the
standard profile it does not depend on the model: the peak comes while the text encoder loads,
before the DiT, which then goes to the GPU a tensor at a time. The drop was 3.7 to 3.8 GB for 28
and 52 blocks, alone and with a temporary merge of two or three checkpoints, all bf16 (M5a,
2026-12-12). The profiles that swap blocks keep the DiT in RAM, so theirs grows with the block
count and with a merge; they were measured with 28 blocks only.

Ported from Anima LoRA Studio (preview/vram_profile.py).
"""

from dataclasses import dataclass

SIDE_STEP = 32  # sd-scripts' anima_minimal_inference requires multiples of 32
BASE_BLOCKS = 28  # the block count the figures were measured with
MIN_BLOCKS = 3  # sd-scripts keeps at least two blocks on the GPU when it swaps
PIXELS_PER_MEGAPIXEL = 1024 * 1024

CUDA_CONTEXT_MIB = 250
TEXT_ENCODER_MIB = 1190
DIT_BF16_MIB = 4050  # with BASE_BLOCKS blocks
DIT_SWAPPED_MIB = 720  # bf16 with all the blocks but two kept in system RAM
DENOISE_MIB_PER_MP = 330
VAE_DECODE_MIB = 300
VAE_DECODE_MIB_PER_MP = 4750
VAE_TILED_DECODE_MIB = 750
VAE_TILED_DECODE_MIB_PER_MP = 150

KEPT_BLOCKS = 2  # sd-scripts allows swapping at most num_blocks - 2

# System RAM the merge of the checkpoints adds to a profile that keeps the DiT in RAM, with
# BASE_BLOCKS blocks: about 1.1 GB in the one measure of M3.0 (2026-11-14, the first version of the
# merge), in proportion to the block count for the others. Kept as it is to be careful: those
# profiles were never measured with a merge. The standard profile needs nothing more (see above).
MERGE_RAM_MIB = 1130

MARGIN_MIB = 512  # free GPU memory left aside
RAM_MARGIN_MIB = 1024  # system RAM left aside, above the threshold of earlyoom on 16 GB


@dataclass(frozen=True)
class GenerationProfile:
    """One way of loading the models: `ram_mib` is the system RAM the script takes with
    BASE_BLOCKS blocks (the models are loaded through the CPU, and swapped blocks stay there)."""

    name: str
    label: str
    swaps_blocks: bool
    vae_tiling: bool
    text_encoder_cpu: bool
    ram_mib: int


PROFILES = (
    GenerationProfile(
        "standard", "bf16, models loaded one at a time", swaps_blocks=False, vae_tiling=False,
        text_encoder_cpu=False, ram_mib=4150,
    ),
    GenerationProfile(
        "block_swap", "DiT blocks swapped to RAM, VAE in tiles", swaps_blocks=True,
        vae_tiling=True, text_encoder_cpu=False, ram_mib=7250,
    ),
    GenerationProfile(
        "low_vram", "Text encoder on the CPU", swaps_blocks=True, vae_tiling=True,
        text_encoder_cpu=True, ram_mib=6400,
    ),
)  # fmt: skip


def _dit_mib(blocks: int) -> int:
    if blocks < MIN_BLOCKS:
        raise ValueError(f"a model has at least {MIN_BLOCKS} blocks, not {blocks}")
    return round(DIT_BF16_MIB * blocks / BASE_BLOCKS)


def blocks_to_swap(profile: GenerationProfile, blocks: int) -> int:
    """How many of the `blocks` blocks of the model the profile keeps in system RAM."""
    return blocks - KEPT_BLOCKS if profile.swaps_blocks else 0


def estimate_mib(
    profile: GenerationProfile, width: int, height: int, blocks: int = BASE_BLOCKS
) -> int:
    """The GPU memory the profile needs for an image of this size with a model of `blocks`."""
    megapixels = width * height / PIXELS_PER_MEGAPIXEL
    text_encoder = 0 if profile.text_encoder_cpu else TEXT_ENCODER_MIB
    dit = DIT_SWAPPED_MIB if profile.swaps_blocks else _dit_mib(blocks)
    denoise = dit + DENOISE_MIB_PER_MP * megapixels
    if profile.vae_tiling:
        decode = VAE_TILED_DECODE_MIB + VAE_TILED_DECODE_MIB_PER_MP * megapixels
    else:
        decode = VAE_DECODE_MIB + VAE_DECODE_MIB_PER_MP * megapixels
    return round(CUDA_CONTEXT_MIB + max(text_encoder, denoise, decode))


def _dit_in_ram(profile: GenerationProfile, gpu: bool) -> bool:
    """True when the DiT stays in system RAM: its blocks are swapped, or there is no GPU and the
    image is made on the CPU (never measured: the estimate only grows with the blocks)."""
    return profile.swaps_blocks or not gpu


def merge_ram_mib(profile: GenerationProfile, blocks: int, *, gpu: bool = True) -> int:
    """The system RAM that merging checkpoints of `blocks` blocks while loading adds to the peak
    of `profile`: none when the DiT is not kept in RAM."""
    if blocks < MIN_BLOCKS:
        raise ValueError(f"a model has at least {MIN_BLOCKS} blocks, not {blocks}")
    return round(MERGE_RAM_MIB * blocks / BASE_BLOCKS) if _dit_in_ram(profile, gpu) else 0


def ram_mib(
    profile: GenerationProfile, blocks: int, *, merging: bool = False, gpu: bool = True
) -> int:
    """The system RAM the profile needs with a model of `blocks` blocks, `merging` when the
    model is merged from checkpoints while it loads, `gpu` False when no GPU can be used."""
    merge = merge_ram_mib(profile, blocks, gpu=gpu) if merging else 0
    more_blocks = _dit_mib(blocks) - DIT_BF16_MIB if _dit_in_ram(profile, gpu) else 0
    return profile.ram_mib + more_blocks + merge


def fallback_chain(
    profiles: tuple[GenerationProfile, ...], width: int, height: int, blocks: int
) -> tuple[GenerationProfile, ...]:
    """`profiles` without the ones that would not use less memory than the profile before them:
    retrying with those after an out-of-memory error would reload the models and fail again."""
    chain: list[GenerationProfile] = []
    for profile in profiles:
        need = estimate_mib(profile, width, height, blocks)
        if not chain or need < estimate_mib(chain[-1], width, height, blocks):
            chain.append(profile)
    return tuple(chain)
