"""The cells of `explore`: the same merge and the same image, each cell with random weights from
a seed of its own.

They are the cells of a grid with one axis (`cell`), so the folder, `grid.json`, the resume, the
sheet and the loading of the model are those of `grid`: the label of a cell is its value on the
axis (`wseed 12345`). The weights of a cell are those of `merge --random-seed N --low X --high X`
(`core/weights_presets.py`), because the cell asks for them in the same way
(`MergeUse.random_seed`), so the merge that is saved is the one that was previewed. The seeds are
those of `explore_seeds.py`.
"""

from collections.abc import Sequence

from anima_merger.preview.explore_seeds import seed_label
from anima_merger.preview.grid_axes import LABEL_AXIS, Axis
from anima_merger.preview.grid_cells import Cell, cell_file_name, index_digits, request_values
from anima_merger.preview.request import GenerationRequest, generation_request

AXIS_NAME = LABEL_AXIS


def explore_cells(base: GenerationRequest, seeds: Sequence[int]) -> tuple[Axis, tuple[Cell, ...]]:
    """The axis and the cells: `base` (a request with a merge, whose weights are not given) with
    each of `seeds` as the random seed of its merge."""
    if base.merge is None:
        raise AssertionError("explore needs a merge")
    labels = tuple(seed_label(seed) for seed in seeds)
    axis = Axis("x", AXIS_NAME, labels)
    start = request_values(base)
    merge = start["merge"]
    if not isinstance(merge, dict):  # pragma: no cover - request_values dumps the merge
        raise AssertionError("the merge was not dumped")
    digits = index_digits([axis])
    cells = tuple(
        Cell(
            number,
            cell_file_name([number], digits),
            ((AXIS_NAME, label),),
            generation_request({**start, "merge": {**merge, "random_seed": seed}}),
        )
        for number, (label, seed) in enumerate(zip(labels, seeds, strict=True), 1)
    )
    return axis, cells
