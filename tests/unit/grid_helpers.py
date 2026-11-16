"""Helpers of the `grid` tests: a fake child that speaks the grid protocol from the job file the
app made, as the real script does, with no torch."""

import json
import os
import stat
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_grid
from anima_merger.cli_generate_plan import Hooks
from anima_merger.preview.blocks_scores import CSV_HEADER
from anima_merger.preview.command import Launch
from anima_merger.preview.grid_sheet_files import with_mark
from anima_merger.preview.run_process import Child
from tests.unit.generate_helpers import FREE_GPU_MIB, FREE_RAM_MIB, NOW, Spawner
from tests.unit.png_helpers import png


def job_path(launch: Launch) -> Path:
    arguments = launch.arguments
    return Path(arguments[arguments.index("--grid_job") + 1])


JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + b"\x00" * 9 + b"\xff\xd9"


def sheet_job_path(launch: Launch) -> Path:
    arguments = launch.arguments
    return Path(arguments[arguments.index("--sheet_job") + 1])


OFF_MEAN_DIFF = 20.0


def fake_mean_diff(position: int, role: str) -> float:
    """The mean difference the fake script reports: none for the reference, a fixed one for the
    LoRA off, and 2 for each place of a group (so the last group ranks first)."""
    return {"ref": 0.0, "off": OFF_MEAN_DIFF}.get(role, 2.0 * position)


def write_blocks(sheets: dict[str, Any]) -> Generator[str]:
    """What the sheet script does for `blocks`: a marked difference image for each cell but the
    reference, the table, and the scores of every cell."""
    folder = Path(sheets["folder"])
    cells = sheets["blocks"]["cells"]
    for cell in cells[1:]:
        path = folder / cell["file"].replace("cell_", "diff_")
        path.write_bytes(png())
        yield f"DIFF: {path}"
    table = folder / "blocks.csv"
    table.write_text(CSV_HEADER + "\n")
    yield f"CSV: {table}"
    for position, cell in enumerate(cells):
        mean = fake_mean_diff(position, cell["role"])
        yield f"SCORE: {cell['file']} {mean} {mean * 2} {mean / OFF_MEAN_DIFF}"


def write_sheets(sheets: dict[str, Any]) -> Generator[str]:
    """What the sheet script does: one marked JPEG for each sheet of the job, and its line (and,
    for `blocks`, its files and scores first)."""
    if sheets.get("blocks"):
        yield from write_blocks(sheets)
    for sheet in sheets["sheets"]:
        path = Path(sheets["folder"]) / sheet["file_name"]
        path.write_bytes(with_mark(JPEG))
        yield f"SHEET: {path}"


@dataclass
class SheetChild:
    """The script that only builds sheets: it reads its job file like the real one."""

    launch: Launch
    code: int = 0
    interrupt: bool = False
    silent: bool = False
    job: dict[str, Any] = field(init=False)
    stopped_with: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.job = json.loads(sheet_job_path(self.launch).read_text())

    def lines(self) -> Generator[str]:
        if self.interrupt:
            raise KeyboardInterrupt
        if self.code:
            yield "ERROR: Pillow, which draws the sheet, is not installed in the runtime"
            return
        if not self.silent:
            yield from write_sheets(self.job)

    def wait(self) -> int:
        return self.code

    def stop(self, grace_s: float) -> None:
        self.stopped_with.append(grace_s)


@dataclass
class GridChild:
    """Says what the script says for the cells of the job: CELL, STEP, then the image of each.

    `fail_after` cells are written, then it says an error and ends with 1; `interrupt_after`
    cells are written, then the next cell's partial file is on disk and Ctrl+C arrives; `keep`
    is the number of a cell whose name is taken while it is written (kept as .partial)."""

    launch: Launch
    fail_after: int | None = None
    interrupt_after: int | None = None
    keep: int | None = None
    sheet_fails: bool = False
    code: int = 0
    job: dict[str, Any] = field(init=False)
    job_mode: str = field(init=False)
    stopped_with: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        path = job_path(self.launch)
        self.job = json.loads(path.read_text())
        self.job_mode = oct(stat.S_IMODE(path.stat().st_mode))

    def lines(self) -> Generator[str]:
        yield f"INFO: {FREE_GPU_MIB} MiB of GPU memory free, {FREE_RAM_MIB} MiB of RAM available"
        yield "PROFILE: standard"
        for written, cell in enumerate(self.job["cells"]):
            if written == self.fail_after:
                yield "ERROR: The generation failed (RuntimeError): out of disk"
                self.code = 1
                return
            yield f"CELL: {cell['number']}/{self.job['total']}"
            yield "STEP: 1/2"
            output = Path(cell["output"])
            partial = output.with_name(output.name + ".partial")
            yield f"PARTIAL: created {partial}"
            partial.write_bytes(b"png:" + cell["png_settings"].encode())
            if written == self.interrupt_after:
                raise KeyboardInterrupt
            if cell["number"] == self.keep:
                output.write_bytes(b"theirs")
                yield f"KEPT: {partial}"
                yield "ERROR: The image was made, but its name was taken meanwhile"
                self.code = 1
                return
            os.link(partial, output)
            partial.unlink()
            yield f"IMAGE: {output}"
        if self.sheet_fails:
            yield "ERROR: The sheet could not be written (OSError): No space left on device"
            self.code = 1
        elif self.job.get("sheets"):
            yield from write_sheets(self.job["sheets"])

    def wait(self) -> int:
        return self.code

    def stop(self, grace_s: float) -> None:
        self.stopped_with.append(grace_s)


def child_of(launch: Launch) -> Child:
    """The fake of the script that was started: the sheet script or the grid script."""
    return SheetChild(launch) if "--sheet_job" in launch.arguments else GridChild(launch)


def use_grid(
    monkeypatch: pytest.MonkeyPatch,
    make_child: Callable[[Launch], Child] = child_of,
) -> Spawner:
    """Replace the process starter and the clock and memory of `grid`."""
    spawner = Spawner(make_child)
    monkeypatch.setattr(cli_grid, "_SPAWN", spawner)
    monkeypatch.setattr(
        cli_grid, "_HOOKS", Hooks(lambda: NOW, lambda index: FREE_GPU_MIB, lambda: FREE_RAM_MIB)
    )
    return spawner
