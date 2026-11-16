"""The lines `explore` prints before and after the lines of its grid, built as plain strings, and
`explore.txt` that holds the commands.

Each cell is a merge with the random seed it was made with. After the run (also when the cells
were already there and only the sheet is built again) the command that saves that very merge is
printed for each, and written to `explore.txt` in the folder of the cells.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.cli_generate_merge_text import ready_merge_command
from anima_merger.cli_grid_plan import GridPlan
from anima_merger.cli_merge_format import role_label
from anima_merger.cli_ready_command import UNUSUAL_NAME_NOTE
from anima_merger.core.errors import AnimaMergerError
from anima_merger.preview.explore_files import EXPLORE_FILE, write_explore_file
from anima_merger.preview.explore_seeds import seed_label
from anima_merger.preview.grid_cells import Cell
from anima_merger.preview.request import MergeUse

KEEP_TITLE = (
    "Merges to keep: run the line of the image you like (change the name after --out to one of "
    "your choice; it is a path in the folder of the cells). Each one saves exactly the merge of "
    "its image (certo for the weights; the precision is the one the preview used)"
)
FILE_WRITTEN = "The same lines are in {path}"
FILE_NOT_WRITTEN = (
    "{name} was not written: {reason}. The lines above are all there is to copy; run the same "
    "command again after you fix that, and no model is loaded"
)


def _merge_of(plan: GridPlan) -> MergeUse:
    merge = plan.plan.request.merge
    if merge is None:
        raise AssertionError("explore has a merge")  # pragma: no cover
    return merge


def explore_lines(plan: GridPlan) -> list[str]:
    """What is explored: the merge, the bounds of the weights, the image values that stay and the
    explore seed that repeats the run."""
    request = plan.plan.request
    merge = _merge_of(plan)
    low, high = merge.low, merge.high
    lines = [
        f"Explore: {len(plan.cells)} temporary {'merge' if len(plan.cells) == 1 else 'merges'} "
        f"({merge.method}), each with random weights for every block between {low:g} and "
        f"{high:g}, one image each with the same prompt and the image seed {request.seed}"
    ]
    lines += [
        f"  {role_label(merge.method, index)}: {safe_text(path.name)}"
        + (f" ({plan.plan.model.generation}, {request.blocks} blocks)" if index == 0 else "")
        for index, path in enumerate(merge.sources)
    ]
    lines.append(
        f"Explore seed: {plan.explore_seed} (the weight seeds of the cells come from it; to "
        f"repeat this run add --explore-seed {plan.explore_seed}; to resume it, also the same "
        f"--count, {len(plan.cells)})"
    )
    lines.append(
        "Nothing is saved by the run: the line that saves each merge is printed at the end and "
        f"written to {EXPLORE_FILE} in the folder"
    )
    return lines


def saved_name(seed: int) -> str:
    """The file the command of the cell of `seed` writes; the user may change it."""
    return f"explore_wseed_{seed}.safetensors"


def _cell_lines(cell: Cell, folder: Path) -> list[str]:
    use = cell.request.merge
    if use is None or use.random_seed is None:
        raise AssertionError("an explore cell has a merge with a seed")  # pragma: no cover
    head = f"# {cell.file_name} ({seed_label(use.random_seed)})"
    out = str(folder / saved_name(use.random_seed))
    absolute = use.model_copy(update={"sources": tuple(path.resolve() for path in use.sources)})
    command = None if safe_text(out) != out else ready_merge_command(absolute, out=out)
    if command is None:
        return [head, f"# no ready command: {UNUSUAL_NAME_NOTE}"]
    return [head, command]


def command_lines(cells: Sequence[Cell], folder: Path) -> list[str]:
    """For each cell, a comment with its image and weight seed and the command that saves it:
    the sources and the output (in `folder`) are absolute paths, so the line works from any
    folder."""
    absolute = folder.resolve()
    return [line for cell in cells for line in _cell_lines(cell, absolute)]


def explore_result_lines(plan: GridPlan) -> list[str]:
    """What `explore` shows after the sheet: the command of each cell, written to `explore.txt`
    (a file that cannot be written is said, and the commands are still shown)."""
    lines = command_lines(plan.cells, plan.folder_path)
    shown = [KEEP_TITLE, *lines]
    try:
        write_explore_file(plan.folder_path, lines)
    except AnimaMergerError as error:
        return [*shown, FILE_NOT_WRITTEN.format(name=EXPLORE_FILE, reason=safe_text(str(error)))]
    return [*shown, FILE_WRITTEN.format(path=safe_text(str(plan.folder_path / EXPLORE_FILE)))]
