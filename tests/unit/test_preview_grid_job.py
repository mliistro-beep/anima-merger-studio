"""The cells of a grid as data on their way from the app to the script: the file, its limits and
the stamps of the models."""

import json
import os
import time
from pathlib import Path

import pytest

from anima_merger.core.merge_snapshot import take_stamps
from anima_merger.preview.grid_job import (
    MAX_GRID_JOB_BYTES,
    GridJob,
    GridJobCell,
    create_grid_job_file,
    grid_job_of,
    read_grid_job_file,
    verify_grid_stamps,
)
from anima_merger.preview.grid_sheet_job import (
    SheetJob,
    SheetSpec,
    SheetTile,
    create_sheet_job_file,
    read_sheet_job_file,
)
from anima_merger.preview.merge_job import (
    JOB_SUFFIX,
    MergeJobError,
    remove_job_file,
    remove_stale_job_files,
)
from anima_merger.preview.request import generation_request


def make_cell(folder: Path, number: int = 1) -> GridJobCell:
    request = generation_request(
        {"checkpoint": folder / "a.safetensors", "blocks": 28, "prompt": "a cat", "seed": number}
    )
    return GridJobCell(
        number=number,
        output=folder / f"cell_{number:02d}.png",
        request=request,
        png_parameters="a cat\nSteps: 30",
        png_settings=json.dumps({"x": number}),
    )


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "a.safetensors"
    path.write_bytes(b"model")
    return path


def job_for(tmp_path: Path, model: Path, count: int = 2) -> GridJob:
    cells = tuple(make_cell(tmp_path, n) for n in range(1, count + 1))
    return grid_job_of(cells, total=4, stamps=take_stamps([model]))


def test_the_job_file_is_new_private_and_read_back_equal(tmp_path: Path, model: Path) -> None:
    job = job_for(tmp_path, model)

    path = create_grid_job_file(tmp_path / "work", job)

    assert path.name.startswith("grid-") and path.name.endswith(JOB_SUFFIX)
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    assert read_grid_job_file(path) == job
    assert (oct(path.parent.stat().st_mode & 0o777)) == "0o700"


def test_the_job_holds_the_total_of_the_grid_and_only_the_cells_to_make(
    tmp_path: Path, model: Path
) -> None:
    job = job_for(tmp_path, model, count=2)

    assert job.total == 4 and [cell.number for cell in job.cells] == [1, 2]


def test_a_job_file_is_never_written_through_a_link(tmp_path: Path, model: Path) -> None:
    work = tmp_path / "work"
    path = create_grid_job_file(work, job_for(tmp_path, model))
    remove_job_file(path)
    victim = tmp_path / "victim"
    victim.write_text("keep")

    created = create_grid_job_file(work, job_for(tmp_path, model))

    assert created != victim and victim.read_text() == "keep"


def test_a_file_that_is_too_large_or_not_a_job_is_refused(tmp_path: Path, model: Path) -> None:
    big = tmp_path / "big.json"
    big.write_bytes(b" " * (MAX_GRID_JOB_BYTES + 1))
    not_a_job = tmp_path / "x.json"
    not_a_job.write_text(json.dumps({"total": 1}))

    with pytest.raises(MergeJobError, match="too large"):
        read_grid_job_file(big)
    with pytest.raises(MergeJobError, match="not a valid grid request"):
        read_grid_job_file(not_a_job)
    with pytest.raises(MergeJobError, match="the grid request cannot be read"):
        read_grid_job_file(tmp_path / "missing.json")


def test_an_unknown_field_is_refused(tmp_path: Path, model: Path) -> None:
    data = json.loads(job_for(tmp_path, model).model_dump_json())
    data["extra"] = 1
    path = tmp_path / "x.json"
    path.write_text(json.dumps(data))

    with pytest.raises(MergeJobError, match="extra"):
        read_grid_job_file(path)


def test_more_cells_than_the_limit_are_refused(tmp_path: Path, model: Path) -> None:
    data = json.loads(job_for(tmp_path, model, count=1).model_dump_json())
    data["cells"] = data["cells"] * 101
    path = tmp_path / "x.json"
    path.write_text(json.dumps(data))

    with pytest.raises(MergeJobError, match="cells"):
        read_grid_job_file(path)


def test_the_stamps_of_the_models_are_checked_before_a_load(tmp_path: Path, model: Path) -> None:
    job = job_for(tmp_path, model)

    verify_grid_stamps(job, [model])

    model.write_bytes(b"changed model")
    with pytest.raises(MergeJobError, match="changed since the command started"):
        verify_grid_stamps(job, [model])


def test_a_model_that_was_not_stamped_is_refused(tmp_path: Path, model: Path) -> None:
    job = job_for(tmp_path, model)

    with pytest.raises(MergeJobError, match="not part of the grid"):
        verify_grid_stamps(job, [tmp_path / "other.safetensors"])


def test_old_grid_job_files_are_swept_with_the_merge_ones(tmp_path: Path) -> None:
    old = tmp_path / "grid-1.json"
    new = tmp_path / "grid-2.json"
    other = tmp_path / "notes.json"
    for path in (old, new, other):
        path.write_text("x")
    past = time.time() - 2 * 24 * 3600
    os.utime(old, (past, past))
    os.utime(other, (past, past))

    failed = remove_stale_job_files(tmp_path)

    assert failed == [] and not old.exists() and new.exists() and other.exists()


def sheet_job(tmp_path: Path) -> SheetJob:
    sheet = SheetSpec(
        file_name="sheet.jpg",
        header=("h",),
        columns=("a",),
        rows=("",),
        tiles=(SheetTile(file="cell_01.png", column=0, row=0),),
    )
    return SheetJob(folder=tmp_path, tile_width=512, tile_height=512, sheets=(sheet,))


def test_the_job_may_carry_the_sheets_to_build_when_the_cells_are_made(
    tmp_path: Path, model: Path
) -> None:
    sheets = sheet_job(tmp_path)
    cells = (make_cell(tmp_path),)

    job = grid_job_of(cells, total=1, stamps=take_stamps([model]), sheets=sheets)
    path = create_grid_job_file(tmp_path / "work", job)

    assert read_grid_job_file(path).sheets == sheets
    assert grid_job_of(cells, total=1, stamps=take_stamps([model])).sheets is None


def test_the_sheet_job_has_a_file_of_its_own_that_is_private_and_read_back_equal(
    tmp_path: Path,
) -> None:
    job = sheet_job(tmp_path)

    path = create_sheet_job_file(tmp_path / "work", job)

    assert path.name.startswith("grid-") and oct(path.stat().st_mode & 0o777) == "0o600"
    assert read_sheet_job_file(path) == job


def test_a_sheet_job_file_that_is_not_one_is_refused(tmp_path: Path) -> None:
    wrong = tmp_path / "x.json"
    wrong.write_text(json.dumps({"folder": "rel"}))

    with pytest.raises(MergeJobError, match="not a valid sheet request"):
        read_sheet_job_file(wrong)
    with pytest.raises(MergeJobError, match="the sheet request cannot be read"):
        read_sheet_job_file(tmp_path / "missing.json")
