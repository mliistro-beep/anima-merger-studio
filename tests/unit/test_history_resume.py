"""What the History can do again with an entry: load the file it wrote into its page, or
resume a grid, a block analysis or an exploration that did not make all its images."""

import json
from pathlib import Path
from typing import Any

import pytest

from anima_merger.history.model import HistoryEntry
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.viewmodel.history_resume import (
    GridResume,
    grid_resume,
    load_target,
    page_of,
    resume_job,
    resume_question,
)
from tests.unit.history_helpers import entry


def grid_folder(tmp_path: Path, *, made: int, total: int = 3, seed: int | None = None) -> Path:
    folder = tmp_path / "grid_x"
    folder.mkdir()
    cells = [{"number": n, "file": f"cell_{n:02d}.png", "values": {}} for n in range(1, total + 1)]
    definition: dict[str, object] = {"base": {}, "axes": []}
    if seed is not None:
        definition["explore"] = {"seed": seed}
    (folder / "grid.json").write_text(json.dumps({"definition": definition, "cells": cells}))
    for number in range(1, made + 1):
        (folder / f"cell_{number:02d}.png").write_bytes(b"png")
    return folder


def grid_entry(tmp_path: Path, *args: str, command: str = "grid", **fields: Any) -> HistoryEntry:
    values: dict[str, Any] = {
        "command": command,
        "args": (command, *args),
        "cwd": tmp_path,
        "outcome": "cancelled",
        "exit_code": 130,
        "outputs": (),
        "sources": (),
    }
    values.update(fields)
    return entry(**values)


# -- Load into the page ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "command", ["merge", "bake", "lora-merge", "lora-resize", "extract", "compat-fix"]
)
def test_the_operations_with_a_recipe_load_into_their_own_page(command: str) -> None:
    assert page_of(command) == command


@pytest.mark.parametrize("command", ["convert", "grid", "generate", "analyze", "inspect"])
def test_the_other_commands_have_no_page_to_load_into(command: str) -> None:
    assert page_of(command) is None


def test_the_file_to_load_is_the_first_model_written_that_is_still_there(tmp_path: Path) -> None:
    gone, there = tmp_path / "gone.safetensors", tmp_path / "there.safetensors"
    there.write_bytes(b"x")
    made = entry(outputs=({"path": gone}, {"path": tmp_path / "a.png"}, {"path": there}))

    assert load_target(made) == there


def test_nothing_is_loaded_for_a_command_without_a_page_or_without_a_model(
    tmp_path: Path,
) -> None:
    model = tmp_path / "m.safetensors"
    model.write_bytes(b"x")
    assert (
        load_target(entry(command="convert", args=("convert",), outputs=({"path": model},))) is None
    )
    assert load_target(entry(outputs=({"path": tmp_path / "gone.safetensors"},))) is None


# -- Resume a grid ----------------------------------------------------------------------------


def test_a_command_that_is_not_a_grid_has_no_resume(tmp_path: Path) -> None:
    assert grid_resume(entry()) is None


def test_a_grid_with_missing_images_is_resumed_with_the_same_command(tmp_path: Path) -> None:
    folder = grid_folder(tmp_path, made=1)
    made = grid_entry(tmp_path, "--model", "/m/a.safetensors", f"--out={folder}")

    resume = grid_resume(made)

    assert resume == GridResume(folder=folder, missing=2, total=3, args=made.args, cwd=tmp_path)


def test_a_relative_out_is_read_from_the_folder_the_run_was_typed_in(tmp_path: Path) -> None:
    folder = grid_folder(tmp_path, made=2)
    made = grid_entry(tmp_path, "--out", "grid_x", command="blocks")

    resume = grid_resume(made)

    assert isinstance(resume, GridResume)
    assert (resume.folder, resume.missing, resume.args) == (folder, 1, made.args)


def test_without_out_the_folder_of_the_images_written_is_given(tmp_path: Path) -> None:
    folder = grid_folder(tmp_path, made=1)
    made = grid_entry(
        tmp_path, "--model", "/m/a.safetensors", outputs=({"path": folder / "cell_01.png"},)
    )

    resume = grid_resume(made)

    assert isinstance(resume, GridResume)
    assert resume.args == (*made.args, f"--out={folder}")


def test_an_exploration_gets_back_its_seed_when_it_was_drawn_at_start(tmp_path: Path) -> None:
    folder = grid_folder(tmp_path, made=1, seed=4242)
    made = grid_entry(tmp_path, "--out", str(folder), "--", "x", command="explore")

    resume = grid_resume(made)

    assert isinstance(resume, GridResume)
    assert resume.args == ("explore", "--out", str(folder), "--explore-seed=4242", "--", "x")


def test_an_exploration_keeps_the_seed_it_was_given(tmp_path: Path) -> None:
    folder = grid_folder(tmp_path, made=1, seed=7)
    made = grid_entry(tmp_path, f"--out={folder}", "--explore-seed=7", command="explore")

    resume = grid_resume(made)

    assert isinstance(resume, GridResume)
    assert resume.args == made.args


def test_a_complete_grid_has_nothing_to_resume(tmp_path: Path) -> None:
    folder = grid_folder(tmp_path, made=3)

    reason = grid_resume(grid_entry(tmp_path, f"--out={folder}"))

    assert isinstance(reason, str)
    assert "nothing to resume" in reason


def test_a_queue_of_grids_is_resumed_from_a_terminal(tmp_path: Path) -> None:
    reason = grid_resume(grid_entry(tmp_path, "--queue", "/m/q.txt"))

    assert isinstance(reason, str)
    assert "--queue" in reason


def test_a_folder_that_is_not_known_cannot_be_resumed(tmp_path: Path) -> None:
    reason = grid_resume(grid_entry(tmp_path, "--model", "/m/a.safetensors"))

    assert isinstance(reason, str)
    assert "not known" in reason


def test_a_folder_without_its_grid_file_cannot_be_resumed(tmp_path: Path) -> None:
    folder = tmp_path / "moved"
    folder.mkdir()

    reason = grid_resume(grid_entry(tmp_path, f"--out={folder}"))

    assert isinstance(reason, str)
    assert "grid.json" in reason


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        json.dumps([1, 2]),
        json.dumps({"cells": "x"}),
        json.dumps({"cells": [{"file": "../evil.png"}]}),
        json.dumps({"cells": [{"file": "/abs.png"}]}),
        json.dumps({"cells": []}),
    ],
)
def test_a_damaged_grid_file_cannot_be_resumed(tmp_path: Path, content: str) -> None:
    folder = tmp_path / "g"
    folder.mkdir()
    (folder / "grid.json").write_text(content)

    reason = grid_resume(grid_entry(tmp_path, f"--out={folder}"))

    assert isinstance(reason, str)
    assert "cannot be read" in reason


def test_a_bad_explore_seed_in_the_grid_file_is_not_used(tmp_path: Path) -> None:
    folder = grid_folder(tmp_path, made=0)
    data = json.loads((folder / "grid.json").read_text())
    data["definition"]["explore"] = {"seed": True}
    (folder / "grid.json").write_text(json.dumps(data))

    reason = grid_resume(grid_entry(tmp_path, f"--out={folder}", command="explore"))

    assert isinstance(reason, str)
    assert "cannot be read" in reason


def test_the_question_says_how_many_images_are_missing_and_where(tmp_path: Path) -> None:
    resume = GridResume(folder=tmp_path, missing=2, total=5, args=("grid",), cwd=tmp_path)

    question = resume_question(resume)

    assert "2 of its 5" in question
    assert str(tmp_path) in question
    assert "Queue" in question


def test_the_job_runs_the_same_line_in_the_folder_it_was_typed_in(tmp_path: Path) -> None:
    resume = GridResume(
        folder=tmp_path / "grid_x", missing=1, total=2, args=("grid", "--out=grid_x"), cwd=tmp_path
    )

    job = resume_job(resume)

    assert (job.args, job.cwd) == (("grid", "--out=grid_x"), tmp_path)
    assert "grid_x" in job.label


def test_an_entry_whose_line_is_another_command_cannot_exist(tmp_path: Path) -> None:
    # the journal is read through HistoryEntry: a line that runs another command than the one
    # it says is refused there, so Resume never queues it
    with pytest.raises(ValueError, match="first argument"):
        grid_entry(tmp_path, args=("setup", "--reinstall-app"))


def test_the_last_out_counts_as_for_the_command(tmp_path: Path) -> None:
    folder = grid_folder(tmp_path, made=1)
    made = grid_entry(tmp_path, "--out", "/elsewhere", f"--out={folder}")

    resume = grid_resume(made)

    assert isinstance(resume, GridResume)
    assert resume.folder == folder


@pytest.mark.parametrize(
    "args",
    [("--out=",), ("--out", "--no-hash"), ("--out",), ("--", "--out=/x")],
)
def test_an_out_without_a_usable_folder_is_not_known(tmp_path: Path, args: tuple[str, ...]) -> None:
    grid_folder(tmp_path, made=1)

    reason = grid_resume(grid_entry(tmp_path, *args))

    assert isinstance(reason, str)
    assert "not known" in reason


@pytest.mark.parametrize("seed", [-1, 2**70])
def test_an_explore_seed_out_of_range_is_not_used(tmp_path: Path, seed: int) -> None:
    folder = grid_folder(tmp_path, made=0, seed=seed)

    reason = grid_resume(grid_entry(tmp_path, f"--out={folder}", command="explore"))

    assert isinstance(reason, str)
    assert "cannot be read" in reason


def test_a_grid_file_with_too_many_cells_is_not_used(tmp_path: Path) -> None:
    folder = grid_folder(tmp_path, made=0, total=MAX_CELLS + 1)

    reason = grid_resume(grid_entry(tmp_path, f"--out={folder}"))

    assert isinstance(reason, str)
    assert "cannot be read" in reason
