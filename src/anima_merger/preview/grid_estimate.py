"""The time a grid is expected to take, from the measures on the reference card.

Measured on an RTX 3060 (2026-11-15): about 10 seconds to load the model again (with its LoRAs),
about 40 seconds more for each load of a merge of two 28-block models, and about 2 seconds per step
at 1024x1024, the time of a step growing with the pixels. These are an estimate (probabile):
another card or a lighter memory profile change it. Standard library and the request only.
"""

import math
from collections.abc import Sequence

from anima_merger.preview.request import GenerationRequest
from anima_merger.preview.vram_profile import PIXELS_PER_MEGAPIXEL

LOAD_SECONDS = 10
MERGE_LOAD_SECONDS = 40  # added to each load when the model is a merge
STEP_SECONDS = 2.0  # at one megapixel
_MINUTE, _HOUR = 60, 3600
LATENT_CHANNELS = 16  # of the DiT latents of Anima
LATENT_SCALE = 8  # pixels per latent value, per side
BYTES_PER_VALUE = 2  # bf16
_MIB = 1 << 20


def estimate_seconds(
    requests: Sequence[GenerationRequest], loads: int, *, merging: bool = False
) -> float:
    """The seconds for `loads` loads of the model (each one a merge when `merging`) and the
    steps of `requests`."""
    steps = sum(
        request.steps * STEP_SECONDS * request.width * request.height / PIXELS_PER_MEGAPIXEL
        for request in requests
    )
    per_load = LOAD_SECONDS + (MERGE_LOAD_SECONDS if merging else 0)
    return loads * per_load + steps


def format_duration(seconds: float) -> str:
    """`45 s`, `3 min 20 s` or `1 h 05 min`: rounded up to the second, then in two units."""
    total = max(1, math.ceil(seconds))
    hours, rest = divmod(total, _HOUR)
    minutes, secs = divmod(rest, _MINUTE)
    if hours:
        return f"{hours} h {minutes:02d} min"
    return f"{minutes} min {secs:02d} s" if minutes else f"{secs} s"


def latents_mib(request: GenerationRequest, count: int) -> int:
    """The system RAM, in MiB rounded up, of the latents of `count` cells kept on the CPU."""
    values = LATENT_CHANNELS * (request.width // LATENT_SCALE) * (request.height // LATENT_SCALE)
    return math.ceil(count * values * BYTES_PER_VALUE / _MIB)
