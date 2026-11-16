"""The scale axis of `grid`: which blocks of the LoRA it scales, and the labels of its values.

`--scale-blocks` is one selection of blocks. The blocks that are really scaled are those of the
selection the LoRA has weights in (as in `blocks`), so the label of a cell and the metadata of its
image say exactly what was done. What cannot be scaled is returned as problems, in the words of
the option, so that one `--check` lists everything. Standard library plus the pure modules of the
preview.
"""

from collections.abc import Sequence

from anima_merger.preview.block_ranges import BlockItem, runs_text
from anima_merger.preview.blocks_cells import BlockSelection
from anima_merger.preview.grid_axes import SCALE_NAME, Axis
from anima_merger.preview.grid_cells import Cell

OPTION = "--scale-blocks"
VALUE_MARK = "x"  # `blocks 12-15 x0.5`, as the metadata of the image writes it


def scale_blocks_of(
    items: Sequence[BlockItem], touched: Sequence[int], block_count: int, lora_number: int
) -> tuple[tuple[int, ...] | None, list[str]]:
    """The blocks the scale axis scales (the blocks of `items` the LoRA has weights in, in
    increasing order), or None with the problems when it cannot be used: a block past the end of
    the model, or none of the blocks with weights in the LoRA (`lora_number`, from 1)."""
    wanted = sorted({block for item in items for block in item.blocks})
    shown = runs_text(wanted)
    past = [block for block in wanted if block >= block_count]
    if past:
        return None, [
            f"{OPTION} {shown}: the model has {block_count} blocks (0 to {block_count - 1}), so "
            f"the blocks {runs_text(past)} do not exist. Choose blocks inside that range"
        ]
    has_weights = set(touched)
    scaled = tuple(block for block in wanted if block in has_weights)
    if not scaled:
        has = runs_text(touched) or "none"
        return None, [
            f"{OPTION} {shown}: LoRA {lora_number} has no weights in these blocks (it has them in "
            f"{has}), so every cell would be the same as the unscaled one. Choose blocks the "
            "LoRA has weights in"
        ]
    return scaled, []


def scale_label(blocks: Sequence[int], value: float, lora_number: int | None = None) -> str:
    """`blocks 12-15 x0.5` for the blocks really scaled and the value; `LoRA 2 blocks 12-15 x0.5`
    when `lora_number` (from 1) is given, because the command has more than one LoRA."""
    label = BlockSelection(tuple(blocks)).label(value, VALUE_MARK)
    return label if lora_number is None else f"LoRA {lora_number} {label}"


def relabel_scale(
    axes: Sequence[Axis],
    cells: Sequence[Cell],
    blocks: Sequence[int],
    lora_number: int | None = None,
) -> tuple[tuple[Axis, ...], tuple[Cell, ...]]:
    """The axes and the cells with the values of the scale axis replaced by their labels (the
    requests are not changed): the sheet, `grid.json` and the resume then hold the blocks and the
    exact values. `lora_number` is given when the label must say which LoRA is scaled."""
    # Two values of the axis never make one label: the axis refuses two texts that are the same
    # number, and the label writes the number (`value_text`), so different numbers differ.
    labels = {
        text: scale_label(blocks, float(text), lora_number)
        for axis in axes
        if axis.name == SCALE_NAME
        for text in axis.values
    }
    new_axes = tuple(
        Axis(axis.flag, axis.name, tuple(labels[text] for text in axis.values))
        if axis.name == SCALE_NAME
        else axis
        for axis in axes
    )
    new_cells = tuple(
        Cell(
            cell.number,
            cell.file_name,
            tuple(
                (name, labels[text] if name == SCALE_NAME else text) for name, text in cell.values
            ),
            cell.request,
        )
        for cell in cells
    )
    return new_axes, new_cells
