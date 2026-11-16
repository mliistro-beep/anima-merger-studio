"""What `grid` finds out for its scale axis before it starts anything: the LoRA that is scaled,
the blocks really scaled (the blocks of `--scale-blocks` that LoRA has weights in) and what stops
the scale from being applied. `blocks` shares the check of a LoRA given twice."""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.cli_generate_plan import Plan
from anima_merger.preview.block_ranges import BlockItem
from anima_merger.preview.grid_axes import SCALE_NAME, Axis
from anima_merger.preview.grid_cells import Cell, ScaleTarget
from anima_merger.preview.scale_axis import scale_blocks_of


def again_problems(plan: Plan, index: int) -> list[str]:
    """The LoRA number `index` (from 0) given again (the same file, also through a link): the scale
    reaches one copy only, so it is refused here with the numbers of the LoRAs, not later by the
    request."""
    scaled = plan.loras[index]
    file = Path(scaled.path).resolve()
    return [
        f"LoRA {scaled.number} ({safe_text(scaled.path.name)}) is given again as LoRA "
        f"{other.number}, and the scale of the blocks would reach only one of the two. Give the "
        "file once (add the two strengths into one)"
        for position, other in enumerate(plan.loras)
        if position != index and Path(other.path).resolve() == file
    ][:1]


def has_scale_axis(axes: Sequence[Axis]) -> bool:
    return any(axis.name == SCALE_NAME for axis in axes)


def scale_target(
    items: Sequence[BlockItem], lora_number: int, plan: Plan
) -> tuple[ScaleTarget | None, list[str]]:
    """What the scale axis scales (the blocks of `items` of LoRA `lora_number`, from 1), or None
    with the problems when it cannot be used. A LoRA that has a problem of its own is said with
    the other problems of the plan."""
    index = lora_number - 1
    lora = plan.loras[index]
    if lora.problem is not None:
        return None, []
    again = again_problems(plan, index)
    if again:
        return None, again
    blocks, problems = scale_blocks_of(items, lora.blocks, plan.request.blocks, lora.number)
    return (None if blocks is None else ScaleTarget(index, blocks)), problems


def zero_strength_problems(cells: Sequence[Cell], target: ScaleTarget) -> list[str]:
    """A cell that scales a LoRA used at strength 0: the script would not read that LoRA and could
    not apply the scale, which would change nothing. Said once, for the first such cell."""
    for cell in cells:
        lora = cell.request.loras[target.lora]
        if lora.block_scale is not None and lora.strength == 0:
            return [
                f"Cell {cell.number} scales blocks of LoRA {target.lora + 1} at strength 0, "
                "where the LoRA is not applied and the scale would change nothing. Leave the "
                "value 0 out of the strength axis, or give the LoRA another strength"
            ]
    return []
