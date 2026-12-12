"""Which memory profile an image would use with the memory that is free now.

The generation script makes the same choice right before it loads anything (`script_run.py`);
the app makes it first, so that a run that cannot fit stops before the files are hashed, and so
that `--check` can say what would happen. The free memory is read by the app: it is what the
script will probably see, not a promise (another program may take memory in between).
Standard library only.
"""

from dataclasses import dataclass
from pathlib import Path

from anima_merger.preview.profile_choice import (
    MemoryBudget,
    ProfileNeed,
    available_ram_mib,
    not_enough_memory,
    usable_profiles,
)
from anima_merger.preview.request import GenerationRequest
from anima_merger.preview.vram_profile import (
    MARGIN_MIB,
    PROFILES,
    RAM_MARGIN_MIB,
    GenerationProfile,
    estimate_mib,
    fallback_chain,
    ram_mib,
)

MEMINFO = Path("/proc/meminfo")
GPU_ADVICE = " Close the programs that use the GPU (Krita, ComfyUI, a browser) and try again."


@dataclass(frozen=True)
class MemoryPlan:
    """The profile chosen (None when none fits), what it needs and what is free now."""

    profile: GenerationProfile | None
    need: ProfileNeed | None
    budget: MemoryBudget
    problem: str | None  # why nothing fits, with what to do


def system_ram_mib(meminfo: Path = MEMINFO) -> int | None:
    """The available system RAM in MiB, or None where /proc/meminfo is not there."""
    try:
        return available_ram_mib(meminfo.read_text(encoding="ascii"))
    except (OSError, UnicodeDecodeError):
        return None


def memory_plan(
    request: GenerationRequest,
    free_vram_mib: int | None,
    available_ram: int | None,
    extra_ram_mib: int = 0,
) -> MemoryPlan:
    """The first profile of the chain for `request` that fits the free memory, as the script
    chooses it; `extra_ram_mib` is RAM the run needs besides the models (the latents of a
    grid)."""
    size = (request.width, request.height)
    gpu = free_vram_mib is not None
    merging = request.merge is not None
    chain = fallback_chain(PROFILES, *size, request.blocks)
    needs = [
        ProfileNeed(
            estimate_mib(profile, *size, request.blocks),
            ram_mib(profile, request.blocks, merging=merging, gpu=gpu) + extra_ram_mib,
        )
        for profile in chain
    ]
    budget = MemoryBudget(free_vram_mib, MARGIN_MIB, available_ram, RAM_MARGIN_MIB)
    usable = usable_profiles(needs, budget)
    if not usable:
        advice = "" if any(budget.fits_vram(need) for need in needs) else GPU_ADVICE
        return MemoryPlan(None, None, budget, not_enough_memory(needs, budget) + advice)
    return MemoryPlan(chain[usable[0]], needs[usable[0]], budget, None)
