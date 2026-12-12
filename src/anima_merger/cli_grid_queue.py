"""`anima-merger grid --queue FILE...`: several grids, one after the other.

Every line of the files is parsed and planned first, with the checks of `--check`; every problem
is listed with the file and the line, and nothing starts if there is one. Then the grids run in
order. A grid that fails does not stop the next one; Ctrl+C stops the whole queue (exit 130):
the cells written stay and the same command resumes, as a grid that is complete is skipped at
once (its sheet is built again only if it is missing). At the end each grid is listed as done,
incomplete (some cells are written) or failed (none is), and the exit code is 1 unless all
are done.
"""

import argparse
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import NoReturn

from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_CANCELLED,
    EXIT_OK,
    EXIT_USAGE,
    print_error,
    print_lines,
)
from anima_merger.cli_format import safe_text
from anima_merger.cli_generate_plan import Hooks
from anima_merger.cli_grid_parser import add_grid_options, check_grid_args
from anima_merger.cli_grid_plan import GridPlan, make_grid_plan
from anima_merger.cli_parsers import SafeArgumentParser
from anima_merger.cli_run import failure_text, guarded
from anima_merger.core.errors import AnimaMergerError
from anima_merger.preview.grid_axes import AxisError
from anima_merger.preview.grid_estimate import format_duration
from anima_merger.preview.grid_queue import QueueError, QueueLine, read_queue_files
from anima_merger.preview.request import GenerationRequestError

EARLY_CANCEL = "Grid cancelled before any image of it was made."
NOT_STARTED = (
    "Queue not started because of the problems above: no grid was run. Fix the lines named "
    "above ('grid --queue FILE --check' lists them again without starting anything)"
)
CHECK_OK = (
    "Every grid of the queue could be made with what is above (the memory is the free memory "
    "now, and another program may take it). Nothing was hashed, written or started (--check)."
)
CHECK_FAILED = (
    "The queue cannot be run yet: {count} {noun} above. Nothing was hashed, written or started "
    "(--check)."
)
STOPPED = (
    "Queue stopped at grid {index} of {total} ({where}). The cells written stay, and so do the "
    "grids that are complete. To resume, run the same command again: a grid that is complete "
    "is skipped at once and the rest is made"
)
ESTIMATE = (
    "Estimated time for the whole queue: about {time} (probabile: the sum of the estimates of "
    "the grids; it is an estimate, not a promise)"
)
ALREADY_COMPLETE = "This grid is already complete, with its sheet: skipped"
MISSING_OUT = (
    "--out is missing. Every grid of a queue needs its own --out folder, so that it can be "
    "resumed and never mixes its images with those of another"
)
CHECK_IN_LINE = (
    "--check cannot be written in a line of the queue, as the grid would run for real. Remove "
    "it from the line and run 'grid --queue FILE --check' instead (FILE is the queue file)"
)
SAME_FOLDER = (
    "this grid writes to the same folder as the grid of {other} ({folder}). Give each grid its "
    "own --out folder"
)
# what the user reads at the end, one line for each grid
_STATUS_LINE = "  {status}: {where} ({written} of {total} cells written{note})"


class _LineParser(SafeArgumentParser):
    """The parser of one line: a usage error is a `QueueError` (the caller names the line)."""

    def error(self, message: str) -> NoReturn:
        raise QueueError(safe_text(message))


@dataclass(frozen=True)
class QueuedGrid:
    line: QueueLine
    args: argparse.Namespace
    plan: GridPlan


@dataclass(frozen=True)
class Planned:
    """What reading the lines found: the grids that could be planned, what is wrong (with the
    file and line) and the exit code for it."""

    grids: tuple[QueuedGrid, ...]
    problems: tuple[str, ...]
    code: int


def _parse_line(line: QueueLine, cli_args: argparse.Namespace) -> argparse.Namespace:
    parser = _LineParser(prog="grid", add_help=False)
    add_grid_options(parser, with_queue=False)
    args = parser.parse_args(list(line.arguments))
    if args.check:
        raise QueueError(CHECK_IN_LINE)
    if args.out is None:
        raise QueueError(MISSING_OUT)
    check_grid_args(args, parser)
    return argparse.Namespace(**{**vars(args), "no_hash": args.no_hash or cli_args.no_hash})


def _plan_line(
    line: QueueLine, cli_args: argparse.Namespace, hooks: Hooks
) -> tuple[QueuedGrid | None, str | None, int]:
    """The planned grid of `line`, or what is wrong with the line and the exit code for it."""
    try:
        args = _parse_line(line, cli_args)
        plan = make_grid_plan(args, hooks)
    except (QueueError, GenerationRequestError, AxisError) as exc:
        return None, f"{line.where}: {exc}", EXIT_USAGE
    except (AnimaMergerError, OSError) as exc:
        return None, f"{line.where}: {failure_text(exc)}", EXIT_BAD_INPUT
    return QueuedGrid(line, args, plan), None, EXIT_OK


def plan_queue(lines: tuple[QueueLine, ...], cli_args: argparse.Namespace, hooks: Hooks) -> Planned:
    """Parse and plan every line (the checks of `--check`); the problems of all of them are
    collected, so one run lists them all."""
    grids: list[QueuedGrid] = []
    problems: list[str] = []
    code = EXIT_OK
    for line in lines:
        grid, problem, line_code = _plan_line(line, cli_args, hooks)
        code = max(code, line_code)
        if problem is not None:
            problems.append(problem)
        if grid is not None:
            grids.append(grid)
    found = [f"{grid.line.where}: {text}" for grid in grids for text in grid.plan.problems]
    found += _folder_problems(grids)
    if found:
        code = max(code, EXIT_BAD_INPUT)
    return Planned(tuple(grids), (*problems, *found), code)


def _folder_problems(grids: list[QueuedGrid]) -> list[str]:
    """Two lines with the same folder would plan the same cells twice."""
    seen: dict[str, QueueLine] = {}
    found = []
    for grid in grids:
        output = grid.plan.plan.output
        if output is None:  # its own problem says why
            continue
        key = os.path.realpath(output)
        if key in seen:
            text = SAME_FOLDER.format(folder=safe_text(str(output)), other=seen[key].where)
            found.append(f"{grid.line.where}: {text}")
        seen.setdefault(key, grid.line)
    return found


def _noun(count: int, singular: str, plural: str) -> str:
    return singular if count == 1 else plural


def _brief(index: int, total: int, grid: QueuedGrid) -> str:
    plan = grid.plan
    where = safe_text(grid.line.where)
    if not plan.to_make:
        return f"[{index}/{total}] {where}: {len(plan.cells)} cells, already written"
    return (
        f"[{index}/{total}] {where}: {len(plan.cells)} cells, {len(plan.to_make)} to make, "
        f"{plan.loads} model {_noun(plan.loads, 'load', 'loads')}, about "
        f"{format_duration(plan.seconds)}"
    )


def _overview(planned: Planned) -> list[str]:
    total = len(planned.grids)
    lines = [_brief(n, total, grid) for n, grid in enumerate(planned.grids, 1)]
    seconds = sum(grid.plan.seconds for grid in planned.grids)
    lines.append(ESTIMATE.format(time=format_duration(seconds)))
    return lines


def _status(grid: QueuedGrid, code: int) -> tuple[str, str]:
    written = grid.plan.written
    total = len(grid.plan.cells)
    if code == EXIT_OK:
        return "done", ""
    if code == EXIT_CANCELLED:  # stopped while it ran: what is written stays, the rest is to make
        return "incomplete", ""
    if written == 0:
        return "failed", ""
    return "incomplete", ", the sheet is missing" if written == total else ""


def _summary(results: list[tuple[QueuedGrid, int]], heading: str = "Queue finished") -> list[str]:
    statuses = [_status(grid, code) for grid, code in results]
    names = [status for status, _ in statuses]
    total = len(results)
    lines = [
        f"{heading}: {total} {_noun(total, 'grid', 'grids')}, {names.count('done')} done, "
        f"{names.count('incomplete')} incomplete, {names.count('failed')} failed"
    ]
    for (grid, _), (status, note) in zip(results, statuses, strict=True):
        lines.append(
            _STATUS_LINE.format(
                status=status,
                where=safe_text(grid.line.where),
                written=grid.plan.written,
                total=len(grid.plan.cells),
                note=note,
            )
        )
    return lines


def _one(
    run_plan: Callable[[GridPlan, argparse.Namespace], int], grid: QueuedGrid
) -> Callable[[], int]:
    return lambda: run_plan(grid.plan, grid.args)


def _run_all(
    grids: tuple[QueuedGrid, ...], run_plan: Callable[[GridPlan, argparse.Namespace], int]
) -> int:
    results: list[tuple[QueuedGrid, int]] = []
    for index, grid in enumerate(grids, 1):
        where = safe_text(grid.line.where)
        print_lines([f"Queue: grid {index} of {len(grids)} ({where})"])
        code = guarded(_one(run_plan, grid), cancelled=EARLY_CANCEL)
        if code == EXIT_CANCELLED:
            print_lines(_summary([*results, (grid, code)], "Queue stopped"))
            print_lines([STOPPED.format(index=index, total=len(grids), where=where)], stderr=True)
            return EXIT_CANCELLED
        results.append((grid, code))
    print_lines(_summary(results))
    return EXIT_OK if all(code == EXIT_OK for _, code in results) else EXIT_BAD_INPUT


def run_queue(
    args: argparse.Namespace,
    hooks: Hooks,
    run_plan: Callable[[GridPlan, argparse.Namespace], int],
) -> int:
    """The command for `--queue`: read, plan, and (unless `--check`) run the grids; the exit
    code."""
    try:
        lines = read_queue_files(args.queue)
    except QueueError as exc:
        print_error(str(exc), error=exc)
        return EXIT_USAGE
    planned = plan_queue(lines, args, hooks)
    warnings = [
        f"{grid.line.where}: {text}"
        for grid in planned.grids
        for text in (*grid.plan.plan.context.warnings, *grid.plan.warnings)
    ]
    print_lines([safe_text(text) for text in warnings], stderr=True)
    print_lines(_overview(planned))
    for problem in planned.problems:
        print_error(problem, group="preview")  # a file, the memory or a value of the run
    if args.check:
        count = len(planned.problems)
        noun = _noun(count, "problem", "problems")
        print_lines([CHECK_FAILED.format(count=count, noun=noun) if count else CHECK_OK])
        return planned.code
    if planned.problems:
        print_lines([NOT_STARTED], stderr=True)
        return planned.code
    return _run_all(planned.grids, run_plan)
