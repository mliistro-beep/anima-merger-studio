"""The lines `blocks` prints before the lines of its grid, built as plain strings."""

from anima_merger.cli_format import safe_text
from anima_merger.cli_grid_plan import GridPlan
from anima_merger.preview.block_ranges import EXTRA_CELLS, runs_text, value_text


def blocks_lines(plan: GridPlan, value: float) -> list[str]:
    """What is analysed: the LoRA, the blocks it has weights in and the value tried."""
    lora = plan.plan.loras[0]
    name = safe_text(lora.path.name)
    tried = len(plan.cells) - EXTRA_CELLS
    scaled = value_text(value)
    lines = [
        f"Blocks analysis of LoRA 1 ({name}) at strength {lora.strength:g}: "
        f"{tried} {'cell' if tried == 1 else 'cells'} with the blocks scaled to {scaled}, "
        "the reference (the LoRA on every block) and the LoRA off"
    ]
    if lora.problem is None:
        lines.append(f"The LoRA has weights in {len(lora.blocks)} blocks: {runs_text(lora.blocks)}")
    return lines
