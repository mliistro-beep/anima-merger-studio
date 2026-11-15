"""The `anima-merger grid` command: make a grid of images with one run of the script.

Imported by `cli` only when the command is used. What is found out first (`cli_grid_plan`: the
base like `generate`, the axes, the cells, the folder and the memory) is printed, and any problem
stops the run before something slow starts. Then the stamps of the model files, the hashes (unless
`--no-hash`), `grid.json`, and the file of the cells in the private `work` folder (removed at the
end of the run, whatever the end), and the script, which makes all the cells in one process
(`runtime_scripts/generate_grid.py`).

The cells already written in the folder of the same grid are not made again (resume it with
`--out`). Ctrl+C (or SIGTERM,
SIGHUP) stops the script and what it started, removes the unfinished images this run created (only
those the script said it created, and never a finished one that could not take its name, `KEPT`),
keeps the written cells and exits with 130; any other end without all the cells is exit 1. Both
say how many cells are written and how to resume: the same command when `--out` was given, else
the same command with `--out` and the folder of this run (the default folder is new each time).
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

import anima_merger
from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_CANCELLED,
    EXIT_OK,
    EXIT_USAGE,
    print_error,
    print_lines,
)
from anima_merger.cli_format import safe_text
from anima_merger.cli_generate import clean_work_folder, leftover_warning, remove_run_file
from anima_merger.cli_generate_errors import GenerationFailed
from anima_merger.cli_generate_format import failure_message, note_lines
from anima_merger.cli_generate_hashes import hash_paths, named_hashes, request_paths
from anima_merger.cli_generate_output import remove_unfinished
from anima_merger.cli_generate_plan import Hooks
from anima_merger.cli_grid_format import (
    CANCELLED,
    FAILED,
    GRID_CANCELLED,
    KEPT_CELL,
    NOT_STARTED,
    NOTHING_TO_MAKE,
    check_summary,
    grid_lines,
    resume_text,
)
from anima_merger.cli_grid_plan import GridPlan, make_grid_plan
from anima_merger.cli_grid_report import GridReporter
from anima_merger.cli_run import guarded
from anima_merger.core.merge_snapshot import FileStamp, take_stamps
from anima_merger.preview.grid_axes import AxisError
from anima_merger.preview.grid_command import grid_launch
from anima_merger.preview.grid_folder import GridFolderError, write_grid_file
from anima_merger.preview.grid_job import (
    GridJobCell,
    check_grid_job_size,
    create_grid_job_file,
    grid_job_of,
)
from anima_merger.preview.image_metadata import image_metadata
from anima_merger.preview.merge_job import MergeJobError
from anima_merger.preview.request import GenerationRequestError
from anima_merger.preview.run_process import Spawn, run_child, spawn_process
from anima_merger.preview.script_run import PARTIAL_SUFFIX, partial_path

# What the run asks the outside world; the tests replace them.
_HOOKS = Hooks()
_SPAWN: Spawn = spawn_process


def _model_files(plan: GridPlan) -> list[Path]:
    seen: dict[Path, None] = {}
    for cell in plan.to_make:
        for path in cell.request.model_files:
            seen.setdefault(path)
    return list(seen)


def _digests(plan: GridPlan, args: argparse.Namespace) -> dict[Path, str] | None:
    """The hash of each file of the cells still to make; None with `--no-hash`."""
    if args.no_hash:
        return None
    paths: list[Path] = []
    for cell in plan.to_make:
        paths += [p for p in request_paths(cell.request) if p not in paths]
    return hash_paths(paths)


def _job_cells(plan: GridPlan, digests: dict[Path, str] | None) -> list[GridJobCell]:
    """The cells still to make, with the texts of their PNG: the hashes of the files of each
    cell (only its own), unless there are no `digests`."""
    cells = []
    for cell in plan.to_make:
        hashes = None if digests is None else named_hashes(request_paths(cell.request), digests)
        metadata = image_metadata(cell.request, anima_merger.__version__, hashes)
        cells.append(
            GridJobCell(
                number=cell.number,
                output=plan.folder_path / cell.file_name,
                request=cell.request,
                png_parameters=metadata.parameters,
                png_settings=metadata.settings,
            )
        )
    return cells


def _written(plan: GridPlan) -> int:
    folder = plan.folder_path
    return sum(os.path.lexists(folder / cell.file_name) for cell in plan.cells)


def _expected_partials(plan: GridPlan) -> frozenset[str]:
    return frozenset(str(partial_path(plan.folder_path / cell.file_name)) for cell in plan.to_make)


def _remove_unfinished(plan: GridPlan, reporter: GridReporter) -> None:
    for text in sorted(reporter.unfinished):
        output = Path(text.removesuffix(PARTIAL_SUFFIX))
        leftover_warning(remove_unfinished(output, created=True, kept=False))


def _kept_text(plan: GridPlan, reporter: GridReporter, resume: str) -> str:
    partial = Path(reporter.kept[0])
    return KEPT_CELL.format(
        file=safe_text(partial.name.removesuffix(PARTIAL_SUFFIX)),
        partial=safe_text(str(partial)),
        done=_written(plan),
        total=len(plan.cells),
        resume=resume,
    )


def _cancelled(plan: GridPlan, reporter: GridReporter, resume: str) -> int:
    text = GRID_CANCELLED.format(done=_written(plan), total=len(plan.cells), resume=resume)
    kept = [] if not reporter.kept else [_kept_text(plan, reporter, resume)]
    print_lines([text, *kept], stderr=True)
    return EXIT_CANCELLED


def _finished(plan: GridPlan, reporter: GridReporter, result: tuple[int, str], resume: str) -> int:
    exit_code, reason = result
    done = _written(plan)
    if reporter.kept:
        raise GenerationFailed(_kept_text(plan, reporter, resume))
    if exit_code == 0 and done == len(plan.cells):
        print_lines([_written_line(plan)])
        return EXIT_OK
    raise GenerationFailed(
        FAILED.format(reason=reason, done=done, total=len(plan.cells), resume=resume)
    )


def _written_line(plan: GridPlan) -> str:
    return f"Grid written: {safe_text(str(plan.folder_path))} ({len(plan.cells)} cells)"


def _run_script(plan: GridPlan, job: Path, args: argparse.Namespace) -> int:
    resume = resume_text(plan.folder_path, out_given=args.out is not None)
    context = plan.plan.context
    encoder, vae, _ = plan.plan.files
    launch = grid_launch(
        context.paths,
        plan.heaviest,
        job=job,
        text_encoder=encoder,
        vae=vae,
        extra_ram_mib=plan.extra_ram_mib,
        gpu_index=context.settings.gpu_index,
    )
    texts = frozenset(text for lora in plan.plan.loras for _kind, text in lora.notes)
    reporter = GridReporter(_expected_partials(plan), texts)
    try:
        result = run_child(_SPAWN, launch, reporter)
    except KeyboardInterrupt:
        reporter.finish()
        _remove_unfinished(plan, reporter)
        return _cancelled(plan, reporter, resume)
    finally:
        reporter.finish()
    _remove_unfinished(plan, reporter)
    reason = failure_message(result, written=False)
    return _finished(plan, reporter, (result.exit_code, reason), resume)


def _check_size(plan: GridPlan, args: argparse.Namespace, stamps: Sequence[FileStamp]) -> None:
    """Refuse a job that the script would refuse, before the (slow) hashes are made."""
    job = grid_job_of(_job_cells(plan, None), total=len(plan.cells), stamps=stamps)
    files = 0 if args.no_hash else sum(len(request_paths(c.request)) for c in plan.to_make)
    try:
        check_grid_job_size(job, hashed_files=files)
    except MergeJobError as exc:
        raise GenerationFailed(str(exc)) from exc


def _start(plan: GridPlan, args: argparse.Namespace) -> int:
    """The stamps of the model files first (a file that changes while it is hashed is then found
    by the script), the size check, the hashes, the file of the cells, `grid.json` (after it,
    so that a failure before leaves no folder behind) and the script."""
    stamps = take_stamps(_model_files(plan))
    _check_size(plan, args, stamps)
    cells = _job_cells(plan, _digests(plan, args))
    work_dir = plan.plan.context.paths.work_dir
    clean_work_folder(work_dir)
    job = create_grid_job_file(work_dir, grid_job_of(cells, total=len(plan.cells), stamps=stamps))
    try:
        try:
            write_grid_file(plan.folder_path, plan.description, parents=args.out is None)
        except GridFolderError as exc:
            raise GenerationFailed(str(exc)) from exc
        return _run_script(plan, job, args)
    finally:
        remove_run_file(job)


def _grid(args: argparse.Namespace) -> int:
    try:
        plan = make_grid_plan(args, _HOOKS)
    except (GenerationRequestError, AxisError) as exc:  # a value that cannot be used: usage error
        print_error(str(exc))
        return EXIT_USAGE
    print_lines([*plan.plan.context.warnings, *plan.warnings], stderr=True)
    print_lines([*grid_lines(plan), *note_lines(plan.plan)])
    for problem in plan.problems:
        print_error(problem)
    if args.check:
        print_lines([check_summary(len(plan.problems))])
        return EXIT_BAD_INPUT if plan.problems else EXIT_OK
    if plan.problems:
        print_lines([NOT_STARTED], stderr=True)
        return EXIT_BAD_INPUT
    if not plan.to_make:
        print_lines([NOTHING_TO_MAKE, _written_line(plan)])
        return EXIT_OK
    return _start(plan, args)


def run_grid(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _grid(args), cancelled=CANCELLED)
