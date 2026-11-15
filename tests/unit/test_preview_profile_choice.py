"""Which memory profiles the generation script may try, given the free GPU memory and RAM."""

import pytest

from anima_merger.preview.profile_choice import (
    MemoryBudget,
    ProfileNeed,
    all_out_of_gpu_memory,
    available_ram_mib,
    lighter_skipped_for_ram,
    next_profile_warning,
    not_enough_memory,
    ram_unknown_warning,
    usable_profiles,
)

# standard, block_swap, low_vram for 28 blocks at 1024x1024: (GPU memory, system RAM) in MiB
NEEDS = [ProfileNeed(5300, 4150), ProfileNeed(1440, 7250), ProfileNeed(1300, 6400)]
PLENTY_OF_RAM = 12000
MARGIN_MIB = 512
RAM_MARGIN_MIB = 1024
BIG_MARGIN_MIB = 1536
BIG_RAM_MARGIN_MIB = 2048


def _budget(
    free_vram: int | None, available_ram: int | None = PLENTY_OF_RAM, big_margins: bool = False
) -> MemoryBudget:
    return MemoryBudget(
        free_vram_mib=free_vram,
        vram_margin_mib=BIG_MARGIN_MIB if big_margins else MARGIN_MIB,
        available_ram_mib=available_ram,
        ram_margin_mib=BIG_RAM_MARGIN_MIB if big_margins else RAM_MARGIN_MIB,
    )


def test_plenty_of_free_memory_starts_with_the_fastest_profile() -> None:
    assert usable_profiles(NEEDS, _budget(11386)) == (0, 1, 2)


def test_less_gpu_memory_starts_with_the_first_profile_that_fits() -> None:
    free = NEEDS[1].vram_mib + MARGIN_MIB

    assert usable_profiles(NEEDS, _budget(free)) == (1, 2)


def test_a_bigger_gpu_margin_starts_from_a_lighter_profile() -> None:
    free = NEEDS[1].vram_mib + BIG_MARGIN_MIB - 1

    assert usable_profiles(NEEDS, _budget(free))[0] == 1
    assert usable_profiles(NEEDS, _budget(free, big_margins=True))[0] == 2


def test_too_little_gpu_memory_fits_nothing_and_says_how_much_is_needed() -> None:
    budget = _budget(300)

    assert usable_profiles(NEEDS, budget) == ()
    needed = NEEDS[-1].vram_mib + MARGIN_MIB
    assert not_enough_memory(NEEDS, budget) == (
        f"Not enough free GPU memory: about {needed} MiB needed, 300 MiB free."
    )


def test_unknown_free_gpu_memory_starts_from_the_first_profile() -> None:
    assert usable_profiles(NEEDS, _budget(None, big_margins=True)) == (0, 1, 2)


def test_profiles_that_do_not_fit_the_available_ram_are_left_out() -> None:
    # Lighter GPU profiles keep DiT blocks in RAM: they are the ones that need more of it.
    standard, block_swap, low_vram = (need.ram_mib for need in NEEDS)
    available = low_vram + RAM_MARGIN_MIB

    assert block_swap > available - RAM_MARGIN_MIB > standard
    assert usable_profiles(NEEDS, _budget(11386, available)) == (0, 2)


def test_a_bigger_ram_margin_leaves_out_more_profiles() -> None:
    available = NEEDS[0].ram_mib + BIG_RAM_MARGIN_MIB - 1

    assert usable_profiles(NEEDS, _budget(11386, available)) == (0,)
    assert usable_profiles(NEEDS, _budget(11386, available, big_margins=True)) == ()


def test_when_only_the_ram_is_short_the_message_says_so() -> None:
    # GPU memory for block_swap only, RAM for neither block_swap nor low_vram: generating
    # anyway would push the system into swap.
    free = NEEDS[1].vram_mib + BIG_MARGIN_MIB
    budget = _budget(free, 5000, big_margins=True)

    assert usable_profiles(NEEDS, budget) == ()
    needed = min(NEEDS[1].ram_mib, NEEDS[2].ram_mib) + BIG_RAM_MARGIN_MIB
    assert not_enough_memory(NEEDS, budget) == (
        f"Not enough free system RAM: about {needed} MiB needed, 5000 MiB available. "
        "Close other programs."
    )


def test_unknown_available_ram_does_not_block() -> None:
    assert usable_profiles(NEEDS, _budget(11386, None)) == (0, 1, 2)


def test_a_profile_fits_the_ram_exactly_at_its_figure_plus_the_margin() -> None:
    exact = NEEDS[0].ram_mib + RAM_MARGIN_MIB

    assert usable_profiles(NEEDS, _budget(11386, exact)) == (0,)
    assert usable_profiles(NEEDS, _budget(11386, exact - 1)) == ()


def test_the_starting_profile_alone_can_be_left_out_for_ram() -> None:
    needs = [ProfileNeed(5000, 8000), ProfileNeed(1300, 4000)]

    assert usable_profiles(needs, _budget(11386, 6000)) == (1,)


def test_without_profiles_nothing_is_usable_and_the_message_says_why() -> None:
    assert usable_profiles([], _budget(11386)) == ()
    assert not_enough_memory([], _budget(None)) == "No memory profile given."


def test_the_fallback_warning_names_the_profile_tried_next() -> None:
    assert next_profile_warning("standard", "low_vram") == (
        "Out of GPU memory with standard, trying low_vram."
    )


def test_lighter_profiles_left_out_for_ram_are_listed() -> None:
    budget = _budget(11386, NEEDS[0].ram_mib + RAM_MARGIN_MIB)

    assert lighter_skipped_for_ram(NEEDS, budget) == (1, 2)
    assert lighter_skipped_for_ram(NEEDS, _budget(11386)) == ()
    assert lighter_skipped_for_ram(NEEDS, _budget(300)) == ()


def test_running_out_after_the_lightest_profile_says_so() -> None:
    assert all_out_of_gpu_memory("low_vram", (), 9000) == (
        "Out of GPU memory even with the lightest profile."
    )


def test_running_out_with_lighter_profiles_left_out_blames_the_ram() -> None:
    # The user must free RAM, not GPU memory: a lighter profile exists but did not fit it.
    assert all_out_of_gpu_memory("standard", ("block_swap", "low_vram"), 5000) == (
        "Out of GPU memory with standard; the lighter profiles (block_swap, low_vram) need "
        "more system RAM than the 5000 MiB available. Close other programs."
    )


@pytest.mark.parametrize(
    "platform, expected",
    [("linux", "System RAM could not be read from /proc/meminfo: profiles are chosen by "
               "GPU memory only."),
     ("win32", None),
     ("darwin", None)],
)  # fmt: skip
def test_unreadable_ram_is_a_warning_only_where_meminfo_should_exist(
    platform: str, expected: str | None
) -> None:
    assert ram_unknown_warning(platform) == expected


MEMINFO = """MemTotal:       16276864 kB
MemFree:         8853504 kB
MemAvailable:   12512256 kB
Buffers:           70000 kB
"""


@pytest.mark.parametrize(
    "text, expected",
    [(MEMINFO, 12219),
     ("MemTotal: 16276864 kB\n", None),
     ("MemAvailable: lots kB\n", None),
     ("", None)],
)  # fmt: skip
def test_available_ram_is_read_from_meminfo(text: str, expected: int | None) -> None:
    assert available_ram_mib(text) == expected
