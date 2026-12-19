"""The memory profiles of the generation and their estimates, by image size and block count."""

import pytest

from anima_merger.preview.vram_profile import (
    BASE_BLOCKS,
    PROFILES,
    GenerationProfile,
    blocks_to_swap,
    estimate_mib,
    fallback_chain,
    ram_mib,
)

STANDARD, BLOCK_SWAP, LOW_VRAM = PROFILES
SQUARE = (1024, 1024)


def test_the_profiles_go_from_the_fastest_to_the_lightest() -> None:
    assert [profile.name for profile in PROFILES] == ["standard", "block_swap", "low_vram"]
    assert [estimate_mib(profile, *SQUARE) for profile in PROFILES] == [5300, 1440, 1300]


def test_with_28_blocks_the_vae_decode_is_the_largest_phase_of_the_standard_profile() -> None:
    # 250 (CUDA) + 300 + 4750 per megapixel; the DiT with its activations is 4380
    assert estimate_mib(STANDARD, *SQUARE, BASE_BLOCKS) == 5300
    assert estimate_mib(STANDARD, 512, 512) == 250 + 4050 + 82  # here the DiT is larger


def test_with_40_blocks_the_dit_is_the_largest_phase() -> None:
    # 4050 MiB for 28 blocks, in proportion for 40; M3.0 measured 6.6 GB against 5.7 GB
    assert estimate_mib(STANDARD, *SQUARE, 40) == 250 + round(4050 * 40 / 28 + 330)
    assert estimate_mib(STANDARD, *SQUARE, 40) > estimate_mib(STANDARD, *SQUARE, 28)


def test_the_profiles_that_swap_blocks_do_not_grow_with_the_block_count() -> None:
    for profile in (BLOCK_SWAP, LOW_VRAM):
        assert estimate_mib(profile, *SQUARE, 52) == estimate_mib(profile, *SQUARE, 28)


def test_a_larger_image_needs_more_memory() -> None:
    for profile in PROFILES:
        assert estimate_mib(profile, 1536, 1536) > estimate_mib(profile, 512, 512)


def test_all_the_blocks_but_two_are_swapped_as_sd_scripts_allows() -> None:
    assert blocks_to_swap(STANDARD, 28) == 0
    assert blocks_to_swap(BLOCK_SWAP, 28) == 26
    assert blocks_to_swap(LOW_VRAM, 40) == 38


def test_the_system_ram_grows_with_the_extra_blocks_only_when_they_stay_in_ram() -> None:
    assert [ram_mib(profile, 28) for profile in PROFILES] == [4150, 7250, 6400]
    extra = round(4050 * 40 / 28) - 4050
    assert [ram_mib(profile, 40) for profile in PROFILES] == [
        4150,  # the peak is the text encoder, before the DiT (M5a)
        7250 + extra,
        6400 + extra,
    ]
    assert ram_mib(STANDARD, 52) == 4150


def test_a_fallback_that_would_not_use_less_memory_is_left_out() -> None:
    twin = GenerationProfile("twin", "same as standard", False, False, False, 4150)

    assert fallback_chain(PROFILES, *SQUARE, 28) == PROFILES
    assert fallback_chain((STANDARD, twin, LOW_VRAM), *SQUARE, 28) == (STANDARD, LOW_VRAM)
    assert fallback_chain((), *SQUARE, 28) == ()


@pytest.mark.parametrize("blocks", [0, 2, -1])
def test_a_block_count_that_cannot_be_is_refused(blocks: int) -> None:
    with pytest.raises(ValueError, match="blocks"):
        estimate_mib(STANDARD, *SQUARE, blocks)
