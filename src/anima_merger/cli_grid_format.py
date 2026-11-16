"""The lines `grid` prints, built as plain strings (no printing, no I/O).

Everything that comes from a file or from the user goes through `safe_text` first.
"""

import shlex
from dataclasses import dataclass
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.cli_generate_format import summary_lines
from anima_merger.cli_grid_plan import GridPlan
from anima_merger.preview.grid_estimate import (
    LOAD_SECONDS,
    MERGE_LOAD_SECONDS,
    STEP_SECONDS,
    format_duration,
)

CANCELLED = "Grid cancelled before any image was made; nothing was written."
NOT_STARTED = "The grid was not made because of the problems above. Nothing was started"
CHECK_OK = (
    "The grid could be made with what is above (the memory is the free memory now, and another "
    "program may take it). Nothing was hashed, written or started (--check)."
)
CHECK_FAILED = (
    "The grid cannot be made yet: {count} {noun} above. Nothing was hashed, written or started "
    "(--check)."
)
ESTIMATE = (
    "Estimated time: about {time} (probabile: about {load} s per model load and {step:g} s per "
    "step at 1024x1024 on an RTX 3060, scaled by the pixels{merge}; your card or the memory "
    "profile change it. It is an estimate, not a promise)"
)
PROGRESS = "{done} of {total} cells are written (they stay). {resume}"
GRID_CANCELLED = "Grid cancelled: " + PROGRESS
KEPT_CELL = (
    "{file} was made, but a file with its name appeared meanwhile and was not replaced. The "
    "image is kept as {partial} (it was not deleted): rename that file to keep it, or move the "
    "other file away and delete this one before you run again. "
) + PROGRESS
IN_USE = (
    "Note: this folder is in use by another run (PID {pid}). A real run would be refused until "
    "it ends; this is not counted as a problem"
)
NOTHING_TO_MAKE = (
    "Every cell of the grid is already written; no model is loaded, only the sheet is built again"
)
SHEET_FAILED = (
    "{reason}. All {total} cells are written (they stay). Run the same command again to build "
    "the sheet (no model is loaded)"
)
FAILED = "{reason}. " + PROGRESS
RESUME_WITH_OUT = "Run the same command again to resume the rest"
RESUME_WITHOUT_OUT = "To resume the rest, run the same command with --out {folder}"


def resume_text(
    folder: Path,
    *,
    out_given: bool,
    explore_seed: int | None = None,
    explore_count: int | None = None,
) -> str:
    """How to resume: the same command when `--out` was given. Without it the default folder is a
    new one each time, so the folder of this run must be passed. An `explore` run also needs its
    explore seed (it is a fresh one each time when not given) and its number of cells (`--count`:
    another number is another run), and says so."""
    if explore_seed is not None:
        seed = f"--explore-seed {explore_seed}"
        seed += "" if explore_count is None else f" and --count {explore_count}"
        if out_given:
            return f"To resume the rest, run the same command again with {seed}"
        quoted = safe_text(shlex.quote(str(folder)))
        return f"To resume the rest, run the same command with --out {quoted} and {seed}"
    if out_given:
        return RESUME_WITH_OUT
    return RESUME_WITHOUT_OUT.format(folder=safe_text(shlex.quote(str(folder))))


@dataclass(frozen=True)
class Done:
    done: int
    total: int


def _axis_line(plan: GridPlan, index: int) -> str:
    axis = plan.axes[index]
    values = ", ".join(safe_text(value) for value in axis.values)
    return f"  {axis.flag}: {axis.name} = {values}"


def _shape(plan: GridPlan) -> str:
    return " x ".join(str(len(axis.values)) for axis in plan.axes)


def _folder_line(plan: GridPlan) -> str:
    folder = safe_text(str(plan.plan.output))
    state = plan.folder
    if state is None or not state.exists:
        return f"Grid folder: {folder} (new)"
    if not state.done:
        return f"Grid folder: {folder} (exists, empty of cells)"
    return (
        f"Grid folder: {folder} (resumes: {len(state.done)} of {len(plan.cells)} cells "
        "already written)"
    )


def grid_lines(plan: GridPlan) -> list[str]:
    """The base of the image, the axes, the cells, the loads and the estimate."""
    lines = summary_lines(plan.plan)
    lines.append(f"Grid: {len(plan.cells)} cells ({_shape(plan)})")
    lines += [_axis_line(plan, index) for index in range(len(plan.axes))]
    lines.append(_folder_line(plan))
    lines.append(
        f"Model loads: {plan.loads} (the text encoder is read once); cells still to make: "
        f"{len(plan.to_make)}"
    )
    lines.append(
        ESTIMATE.format(
            time=format_duration(plan.seconds),
            load=LOAD_SECONDS,
            step=STEP_SECONDS,
            merge=_merge_cost(plan),
        )
    )
    return lines


def _merge_cost(plan: GridPlan) -> str:
    if plan.heaviest.merge is None:
        return ""
    return f", and {MERGE_LOAD_SECONDS} s more per load for the merge"


def check_summary(problems: int) -> str:
    """The last line of `--check`."""
    if not problems:
        return CHECK_OK
    return CHECK_FAILED.format(count=problems, noun="problem" if problems == 1 else "problems")
