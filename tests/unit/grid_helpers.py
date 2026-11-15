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
from anima_merger.preview.command import Launch
from anima_merger.preview.run_process import Child
from tests.unit.generate_helpers import FREE_GPU_MIB, FREE_RAM_MIB, NOW, Spawner


def job_path(launch: Launch) -> Path:
    arguments = launch.arguments
    return Path(arguments[arguments.index("--grid_job") + 1])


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

    def wait(self) -> int:
        return self.code

    def stop(self, grace_s: float) -> None:
        self.stopped_with.append(grace_s)


def use_grid(
    monkeypatch: pytest.MonkeyPatch,
    make_child: Callable[[Launch], Child] = GridChild,
) -> Spawner:
    """Replace the process starter and the clock and memory of `grid`."""
    spawner = Spawner(make_child)
    monkeypatch.setattr(cli_grid, "_SPAWN", spawner)
    monkeypatch.setattr(
        cli_grid, "_HOOKS", Hooks(lambda: NOW, lambda index: FREE_GPU_MIB, lambda: FREE_RAM_MIB)
    )
    return spawner
