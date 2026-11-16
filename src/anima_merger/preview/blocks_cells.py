"""The cells of `blocks`: the same image made with the LoRA as it is (the reference), with each
group of blocks of the LoRA scaled to a value, and with the LoRA off.

They are the cells of a grid with one axis (`cell`), so the folder, `grid.json`, the resume, the
sheet and the loading of the model are those of `grid` (`grid_cells.py`, `grid_folder.py`,
`grid_sheet.py`): the label of each cell is its value on the axis. The cells come in the order
reference, the groups, off. Each cell loads the model on its own, since the LoRA differs.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

from anima_merger.preview.block_ranges import (
    BlockItem,
    check_cell_count,
    runs_text,
    split_groups,
    value_text,
)
from anima_merger.preview.grid_axes import LABEL_AXIS, Axis
from anima_merger.preview.grid_cells import Cell, cell_file_name, index_digits, request_values
from anima_merger.preview.grid_sheet import clean, shorten
from anima_merger.preview.grid_sheet_job import MAX_TEXT_CHARS, BlocksCell, BlocksSpec
from anima_merger.preview.request import BlockScale, GenerationRequest, generation_request

AXIS_NAME = LABEL_AXIS
REFERENCE_LABEL = "ref"
OFF_LABEL = "off"
_SEVERAL = ("-", ",")


@dataclass(frozen=True)
class BlockSelection:
    """The blocks of one cell: the blocks that are really scaled (in increasing order). The label
    writes exactly those, the same as the metadata of the image does."""

    blocks: tuple[int, ...]

    @property
    def text(self) -> str:
        return runs_text(self.blocks)

    @property
    def noun(self) -> str:
        return "blocks" if any(mark in self.text for mark in _SEVERAL) else "block"

    def label(self, value: float, mark: str = "@") -> str:
        """`blocks 0-6 @0.5` (`block 5 @0.5` for one block); `mark` goes before the value."""
        return f"{self.noun} {self.text} {mark}{value_text(value)}"


def group_selections(touched: Sequence[int], groups: int) -> tuple[BlockSelection, ...]:
    """`groups` runs of the blocks the LoRA has weights in (BlockListError when it cannot)."""
    check_cell_count(groups, "--groups")
    return tuple(BlockSelection(g) for g in split_groups(touched, groups))


def _item_problem(item: BlockItem, touched: Sequence[int], block_count: int) -> str | None:
    if item.last >= block_count:
        return (
            f"--blocks {item.text}: the model has {block_count} blocks (0 to {block_count - 1}), "
            "so this block does not exist. Choose blocks inside that range"
        )
    if not any(block in touched for block in item.blocks):
        return (
            f"--blocks {item.text}: the LoRA has no weights in these blocks (it has them in "
            f"{runs_text(touched)}), so the cell would be the same as the reference. Choose "
            "blocks the LoRA has weights in"
        )
    return None


def _repeat_problem(item: BlockItem, blocks: tuple[int, ...], first: BlockItem) -> str:
    return (
        f"--blocks {item.text}: the LoRA has weights in {runs_text(blocks)} of it, the same "
        f"blocks as --blocks {first.text}, so the cell would be the same image twice. Remove "
        "one of the two items"
    )


def item_selections(
    items: Sequence[BlockItem], touched: Sequence[int], block_count: int
) -> tuple[tuple[BlockSelection, ...], list[str]]:
    """One selection for each item that can be used: the blocks of the item the LoRA has weights
    in. What cannot be used is returned as problems, in the order of the items (also an item that
    ends up with the same blocks as an earlier one)."""
    selections: list[BlockSelection] = []
    problems: list[str] = []
    made: dict[tuple[int, ...], BlockItem] = {}
    for item in items:
        problem = _item_problem(item, touched, block_count)
        if problem is None:
            blocks = tuple(b for b in item.blocks if b in touched)
            if blocks in made:
                problem = _repeat_problem(item, blocks, made[blocks])
            else:
                made[blocks] = item
                selections.append(BlockSelection(blocks))
        if problem is not None:
            problems.append(problem)
    return tuple(selections), problems


def _cell(number: int, digits: int, label: str, request: GenerationRequest) -> Cell:
    return Cell(number, cell_file_name([number], digits), ((AXIS_NAME, label),), request)


def _with_analysed(
    base: GenerationRequest, analysed: int, scale: BlockScale | None
) -> GenerationRequest:
    values = request_values(base)
    loras = list(cast(list[dict[str, object]], values["loras"]))
    loras[analysed] = {**loras[analysed], "block_scale": scale}
    return generation_request({**values, "loras": loras})


def _without_analysed(base: GenerationRequest, analysed: int) -> GenerationRequest:
    values = request_values(base)
    loras = [
        lora
        for number, lora in enumerate(cast(list[dict[str, object]], values["loras"]))
        if number != analysed
    ]
    return generation_request({**values, "loras": loras})


def block_cells(
    base: GenerationRequest, analysed: int, selections: Sequence[BlockSelection], value: float
) -> tuple[Axis, tuple[Cell, ...]]:
    """The axis and the cells: `base` as the reference (its LoRA number `analysed`, counting from
    0, at its strength on every block), one cell for each selection with those blocks of the LoRA
    scaled by `value`, and the cell with that LoRA left out (the others stay). BlockListError
    when they are more than a grid can hold."""
    check_cell_count(len(selections), "the blocks to try")
    labels = (
        REFERENCE_LABEL,
        *(selection.label(value) for selection in selections),
        OFF_LABEL,
    )
    axis = Axis("x", AXIS_NAME, labels)
    requests = (
        base,
        *(
            _with_analysed(base, analysed, BlockScale(blocks=s.blocks, value=value))
            for s in selections
        ),
        _without_analysed(base, analysed),
    )
    digits = index_digits([axis])
    cells = tuple(
        _cell(number, digits, label, request)
        for number, (label, request) in enumerate(zip(labels, requests, strict=True), 1)
    )
    return axis, cells


def _text(text: str) -> str:
    return shorten(clean(text), MAX_TEXT_CHARS)


def _blocks_cell(cell: Cell, role: Literal["ref", "group", "off"], analysed: int) -> BlocksCell:
    label = _text(dict(cell.values)[AXIS_NAME])
    if role != "group":
        return BlocksCell(file=cell.file_name, role=role, label=label, blocks="", value="")
    scale = cell.request.loras[analysed].block_scale
    if scale is None:  # a group cell always carries its scale
        raise AssertionError("a group cell has no scale")  # pragma: no cover
    return BlocksCell(
        file=cell.file_name,
        role=role,
        label=label,
        blocks=_text(runs_text(scale.blocks)),
        value=value_text(scale.value),
    )


def blocks_spec(cells: Sequence[Cell], analysed: int) -> BlocksSpec:
    """The cells of `block_cells` as the sheet script needs them to score them: the first is the
    reference, the last the LoRA off, the others the groups (their blocks and value are read
    from the scale of the LoRA number `analysed` of each)."""
    return BlocksSpec(
        cells=(
            _blocks_cell(cells[0], "ref", analysed),
            *(_blocks_cell(cell, "group", analysed) for cell in cells[1:-1]),
            _blocks_cell(cells[-1], "off", analysed),
        )
    )
