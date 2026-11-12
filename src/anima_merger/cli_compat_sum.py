"""The sum of all the LoRAs and the base checkpoint in the text of `compat`.

The sum is shown from three LoRAs on (for two, the pair is the sum). Its limits are those of a pair
times sqrt(N / 2), so that independent LoRAs stay green at any N (to verify on Anima). The base line
compares the sum with the base tensors that some LoRA touches, not with the whole checkpoint, and
has no light yet.
"""

from anima_merger.cli_compat_table import number
from anima_merger.cli_format import percent
from anima_merger.cli_op_format import RELIABILITY_LABELS
from anima_merger.core.compat_types import CompatReport, Light
from anima_merger.core.compat_verdict import (
    STRENGTH_RED_ABOVE,
    STRENGTH_YELLOW_FROM,
    block_ranges,
    sum_factor,
)
from anima_merger.core.safety_types import Reliability

MIN_LORAS_FOR_SUM = 3
TOP_BLOCKS = 5
_DIGITS = 2
_LIGHTS = (Light.RED, Light.YELLOW)  # the order of the line of lit blocks


def combined_lines(report: CompatReport) -> list[str]:
    """The sum of all the LoRAs: its ratio, light and limits, and the blocks with a light."""
    count = len(report.loras)
    if count < MIN_LORAS_FOR_SUM:
        return []
    total = report.combined
    factor = sum_factor(count)
    light = "n/a" if total.total_light is None else total.total_light.value
    lines = [
        f"All the LoRAs together ({count}):",
        f"  the sum is {number(total.strength_ratio, '.2f')} times the strongest alone "
        f"(light {light}; the sum over the whole model)",
        f"  limits for {count} LoRAs: yellow from {STRENGTH_YELLOW_FROM * factor:.2f}, red above "
        f"{STRENGTH_RED_ABOVE * factor:.2f} (the limits of a pair, {STRENGTH_YELLOW_FROM} and "
        f"{STRENGTH_RED_ABOVE}, times sqrt({count} / 2); to verify on Anima)",
    ]
    lit = []
    for light_value in _LIGHTS:
        blocks = [row.block for row in total.blocks if row.light is light_value]
        if blocks:
            lit.append(f"{light_value.value} in blocks {block_ranges(blocks)}")
    if lit:
        lines.append(f"  blocks with a light: {'; '.join(lit)}")
    return lines


def base_lines(report: CompatReport) -> list[str]:
    """The sum of the updates against the base tensors the LoRAs touch."""
    total = report.combined
    if total.relative_to_touched_base is None:
        if not report.base_given:
            return []
        return [
            "Base checkpoint: no change could be measured, because no tensor the LoRAs touch "
            f"could be read from it ({total.base_unread_modules} modules; see the module problems "
            "below)"
        ]
    change = percent(total.relative_to_touched_base, _DIGITS)
    lines = [
        f"Base checkpoint: the sum of the updates changes the weights it touches by {change} "
        f"(reliability of the number: {RELIABILITY_LABELS[Reliability.CERTAIN]})",
        "  Only the tensors that some LoRA touches are counted, not the whole checkpoint, and "
        "this number has no light yet: what a given change does to the images is to verify on "
        "Anima",
    ]
    ranked = sorted(
        (row for row in total.blocks if row.relative_to_touched_base is not None),
        key=lambda row: (-(row.relative_to_touched_base or 0.0), row.block),
    )[:TOP_BLOCKS]
    if ranked:
        shown = ", ".join(
            f"{row.block} ({percent(row.relative_to_touched_base or 0.0, _DIGITS)})"
            for row in ranked
        )
        lines.append(f"  blocks that change most: {shown}")
    if total.base_unread_modules:
        lines.append(
            f"  {total.base_unread_modules} modules changed by a LoRA could not be read from the "
            "base and are left out of the number (see the module problems below)"
        )
    return lines
