"""What `grid` finds out before it starts anything, shared by a run and by `--check`.

It builds on the plan of `generate` for the base request (the checkpoint or merge, the LoRAs, the
text encoder and the VAE, the runtime), with the grid folder in place of the image. Then it checks
what the axes add: the checkpoints of a model axis (each like `--model`, with the LoRAs against
each), the merges of the merge axes (the checks of `merge` for each distinct one), the cells
(every value against the limits of the request), the folder (a new one, or the same grid to resume,
or a refusal), and the memory for the heaviest cell. What cannot be used is collected as `problems`
so that one `--check` lists everything.
"""

import argparse
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import anima_merger
from anima_merger.cli_format import safe_text
from anima_merger.cli_generate_context import Context
from anima_merger.cli_generate_loras import inspect_loras
from anima_merger.cli_generate_merge import (
    MergeSetup,
    memory_with_merge_advice,
    prepare_merge_use,
)
from anima_merger.cli_generate_output import resolve_grid_folder
from anima_merger.cli_generate_plan import Destination, Hooks, Plan, make_plan, output_stem
from anima_merger.cli_grid_scale import has_scale_axis, scale_target, zero_strength_problems
from anima_merger.cli_lora_groups import GROUPS_DEST
from anima_merger.cli_run import failure_text
from anima_merger.core.arch import detect_anima
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import read_header, refuse_scaled_fp8
from anima_merger.preview.connector import refuse_connector
from anima_merger.preview.grid_axes import Axis
from anima_merger.preview.grid_cells import Cell, expand_cells, group_cells
from anima_merger.preview.grid_estimate import estimate_seconds, latents_mib
from anima_merger.preview.grid_folder import (
    FolderState,
    GridFolderError,
    grid_description,
    inspect_folder,
)
from anima_merger.preview.grid_sheet_job import BlocksSpec
from anima_merger.preview.memory_plan import memory_plan
from anima_merger.preview.request import GenerationRequest, MergeUse
from anima_merger.preview.scale_axis import relabel_scale


@dataclass(frozen=True)
class GridPlan:
    plan: Plan  # the base: its memory is that of the heaviest cell, its output the grid folder
    axes: tuple[Axis, ...]
    cells: tuple[Cell, ...]
    to_make: tuple[Cell, ...]  # the cells whose image is not there yet
    folder: FolderState | None  # None when the folder cannot be used
    description: dict[str, object]
    heaviest: GenerationRequest
    extra_ram_mib: int  # the latents that wait on the CPU
    loads: int  # the loads of the model for the cells still to make
    seconds: float  # the estimate for them
    warnings: tuple[str, ...]  # of the checks of the merges
    problems: tuple[str, ...]
    blocks: BlocksSpec | None = None  # `blocks`: the cells the script scores before the sheet
    explore_seed: int | None = None  # `explore`: the seed its weight seeds come from

    @property
    def written(self) -> int:
        """How many cells have their image in the folder now."""
        folder = self.folder_path
        return sum(os.path.lexists(folder / cell.file_name) for cell in self.cells)

    @property
    def folder_path(self) -> Path:
        output = self.plan.output
        if output is None:
            raise AssertionError("a plan with problems has no folder")  # pragma: no cover
        return output


GRID_PREFIX = "grid"
# What decides the cells: the axes, the cells and the problems found for them (from the base plan)
Layout = Callable[[argparse.Namespace, Plan], tuple[tuple[Axis, ...], tuple[Cell, ...], list[str]]]


def _destination_in(prefix: str) -> Destination:
    def destination(
        args: argparse.Namespace, context: Context, request: GenerationRequest, hooks: Hooks
    ) -> tuple[Path | None, str | None]:
        try:
            folder = resolve_grid_folder(
                args.out, context.settings, context.paths, output_stem(request), hooks.clock, prefix
            )
        except AnimaMergerError as exc:
            return None, str(exc)
        return folder, None

    return destination


def _model_values(axes: tuple[Axis, ...]) -> list[Path]:
    return [
        Path(os.path.abspath(value))
        for axis in axes
        if axis.name == "model"
        for value in axis.values
    ]


def _axis_models(
    args: argparse.Namespace, axes: tuple[Axis, ...], plan: Plan
) -> tuple[dict[Path, int], list[str]]:
    """The block count of each checkpoint of the model axis, and what is wrong with them (each
    is checked like `--model`, and the LoRAs against each)."""
    blocks_of: dict[Path, int] = {}
    problems: list[str] = []
    for path in _model_values(axes):
        name = safe_text(path.name)
        try:
            header = read_header(path)
            refuse_scaled_fp8(header)
            model = detect_anima(header)
            refuse_connector(model)
        except (AnimaMergerError, OSError) as exc:
            problems.append(
                f"The model {name} of the model axis cannot be used: {failure_text(exc)}"
            )
            blocks_of[path] = plan.request.blocks  # so that the cells can still be listed
            continue
        blocks = blocks_of[path] = model.block_count
        if path == plan.request.checkpoint:
            continue  # the LoRAs were checked against it with the base
        loras = inspect_loras(getattr(args, GROUPS_DEST), blocks)
        problems += [f"With the model {name}: {lora.problem}" for lora in loras if lora.problem]
    return blocks_of, problems


def _merge_checks(cells: tuple[Cell, ...], plan: Plan) -> tuple[list[str], list[str]]:
    """The checks of `merge` for each merge of the cells that is not the base one: (problems,
    warnings)."""
    base = plan.request.merge
    uses: dict[str, MergeUse] = {}
    for cell in cells:
        use = cell.request.merge
        if use is not None and use != base:
            uses.setdefault(use.model_dump_json(), use)
    problems: list[str] = []
    warnings: list[str] = []
    for use in uses.values():
        try:
            setup: MergeSetup = prepare_merge_use(use)
        except (AnimaMergerError, OSError) as exc:
            problems.append(f"A merge of the grid cannot be made: {failure_text(exc)}")
            continue
        problems += [p for p in setup.problems if p not in problems]
        warnings += [w for w in setup.warnings if w not in warnings]
    return problems, warnings


def _folder(
    plan: Plan, description: dict[str, object], cells: tuple[Cell, ...]
) -> tuple[FolderState | None, str | None]:
    if plan.output is None:
        return None, None
    try:
        return inspect_folder(plan.output, description, cells), None
    except GridFolderError as exc:
        return None, str(exc)


def _axis_layout(
    args: argparse.Namespace, plan: Plan
) -> tuple[tuple[Axis, ...], tuple[Cell, ...], list[str]]:
    """The cells of the axes of `grid`: every combination of their values."""
    axes: tuple[Axis, ...] = args.axes
    blocks_of, problems = _axis_models(args, axes, plan)
    if not has_scale_axis(axes):
        return axes, expand_cells(plan.request, axes, blocks_of), problems
    target, scale_problems = scale_target(args.scale_items, args.scale_lora, plan)
    cells = expand_cells(plan.request, axes, blocks_of, target)
    if target is None:  # the problems say why; the cells are those of the unscaled LoRA
        return axes, cells, [*problems, *scale_problems]
    named = target.lora + 1 if len(plan.loras) > 1 else None  # one LoRA: no number to say
    scaled_axes, scaled_cells = relabel_scale(axes, cells, target.blocks, named)
    zero = zero_strength_problems(scaled_cells, target)
    return scaled_axes, scaled_cells, [*problems, *scale_problems, *zero]


def make_grid_plan(
    args: argparse.Namespace,
    hooks: Hooks,
    layout: Layout = _axis_layout,
    prefix: str = GRID_PREFIX,
    explore_seed: int | None = None,
) -> GridPlan:
    """Everything the run needs, and what is wrong; the typed errors of the files and
    GenerationRequestError (a value outside the limits of the request) go on. `layout` makes the
    cells (`blocks` and `explore` give their own) and `prefix` starts the name of the default
    folder; `explore_seed` is part of what a resumed folder must match."""
    plan = make_plan(args, hooks, _destination_in(prefix))
    axes, cells, problems = layout(args, plan)
    merge_problems, warnings = _merge_checks(cells, plan)
    scale_lora = args.scale_lora if has_scale_axis(axes) else None
    description = grid_description(
        plan.request, axes, cells, anima_merger.__version__, scale_lora, explore_seed
    )
    folder, folder_problem = _folder(plan, description, cells)
    done = () if folder is None else folder.done
    to_make = tuple(cell for cell in cells if cell.number not in done)
    heaviest = max(cells, key=lambda cell: cell.request.blocks).request
    extra = latents_mib(heaviest, len(to_make))
    gpu = hooks.free_gpu_mib(plan.context.settings.gpu_index)
    ram = hooks.available_ram_mib()
    needed = memory_plan(heaviest, gpu, ram, extra)
    memory = memory_with_merge_advice(heaviest, needed, gpu, ram, extra)
    base_problems = [p for p in plan.problems if p != plan.memory.problem]
    found = [*base_problems, *problems, *merge_problems, folder_problem, memory.problem]
    loads = len(group_cells(to_make, lambda cell: cell.request))
    return GridPlan(
        plan=replace(plan, memory=memory),
        axes=axes,
        cells=cells,
        to_make=to_make,
        folder=folder,
        description=description,
        heaviest=heaviest,
        extra_ram_mib=extra,
        loads=loads,
        seconds=estimate_seconds(
            [cell.request for cell in to_make], loads, merging=heaviest.merge is not None
        ),
        warnings=tuple(warnings),
        problems=tuple(text for text in found if text is not None),
        explore_seed=explore_seed,
    )
