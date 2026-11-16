"""The script that only builds sheets, and the sheets at the end of a grid run."""

import sys
from pathlib import Path
from typing import Any

import pytest

from anima_merger.preview.grid_job import create_grid_job_file
from anima_merger.preview.grid_sheet_job import create_sheet_job_file
from anima_merger.runtime_scripts import generate_grid, make_sheet
from tests.unit import fake_pillow
from tests.unit.test_runtime_scripts_generate import PROFILE
from tests.unit.test_runtime_scripts_generate_grid import (
    Fakes,
    cell,
    job_of,
    run_grid,
)
from tests.unit.test_runtime_scripts_generate_grid import run_main as run_grid_main
from tests.unit.test_runtime_scripts_sheet_draw import folder_of, spec


def run_main(monkeypatch: pytest.MonkeyPatch, job_file: Path) -> int:
    monkeypatch.setattr(sys, "argv", ["make_sheet", "--sheet_job", str(job_file)])
    return make_sheet.main()


def test_the_sheet_script_builds_the_sheets_of_its_job_and_says_where(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_pillow.install(monkeypatch)
    path = create_sheet_job_file(tmp_path / "work", folder_of(tmp_path))

    assert run_main(monkeypatch, path) == 0

    assert capsys.readouterr().out == f"SHEET: {tmp_path / 'sheet.jpg'}\n"


def test_a_job_that_cannot_be_read_is_an_error_line_and_nothing_is_drawn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "grid-x.json"
    bad.write_text("{}")

    assert run_main(monkeypatch, bad) == 1

    assert "not a valid sheet request" in capsys.readouterr().out


def test_the_sheets_are_built_after_the_cells_of_a_grid_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    Fakes(monkeypatch)
    fake_pillow.install(monkeypatch)
    sheets = folder_of(tmp_path, spec(files=("cell_01.png",)), cells=("cell_01.png",))
    job = job_of(cell(1, tmp_path)).model_copy(update={"sheets": sheets})
    (tmp_path / "cell_01.png").unlink()

    code, _ = run_grid(job, [PROFILE])
    capsys.readouterr()
    said: list[tuple[str, str]] = []
    generate_grid.finish(job, code, lambda kind, text: said.append((kind, text)))

    assert said == [("SHEET", str(tmp_path / "sheet.jpg"))]


@pytest.mark.parametrize("code", [1, 3])
def test_no_sheet_is_built_when_the_run_did_not_make_every_cell(code: int, tmp_path: Path) -> None:
    sheets = folder_of(tmp_path)
    job = job_of(cell(1, tmp_path)).model_copy(update={"sheets": sheets})
    said: list[Any] = []

    assert generate_grid.finish(job, code, lambda *args: said.append(args)) == code

    assert said == []


def test_a_run_without_sheets_ends_with_its_own_code(tmp_path: Path) -> None:
    assert generate_grid.finish(job_of(cell(1, tmp_path)), 0, lambda *args: None) == 0


def test_main_builds_the_sheets_when_the_run_ends_well(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_pillow.install(monkeypatch)
    sheets = folder_of(tmp_path, spec(files=("cell_01.png",)), cells=("cell_01.png",))
    (tmp_path / "cell_01.png").unlink()
    job = job_of(cell(1, tmp_path)).model_copy(update={"sheets": sheets})
    path = create_grid_job_file(tmp_path / "work", job)
    monkeypatch.setattr(generate_grid, "run", lambda *args: 0)

    assert run_grid_main(monkeypatch, path) == 0

    assert capsys.readouterr().out == f"SHEET: {tmp_path / 'sheet.jpg'}\n"


def test_the_sheet_script_scores_a_blocks_job_before_it_draws_the_sheet(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.test_runtime_scripts_blocks_draw import blocks_job, standard_pixels

    standard_pixels(fake_pillow.install(monkeypatch))
    path = create_sheet_job_file(tmp_path / "work", blocks_job(tmp_path))

    assert run_main(monkeypatch, path) == 0

    kinds = [line.split(":")[0] for line in capsys.readouterr().out.splitlines()]
    assert kinds == ["DIFF", "DIFF", "CSV", "SCORE", "SCORE", "SCORE", "SHEET"]
