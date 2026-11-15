"""`grid` and its sheet: the data the script is given, the lines that say where the sheet is, the
run that only builds the sheet of a finished grid, and what is said when it fails."""

import json
from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.preview.grid_sheet_files import is_our_sheet
from tests.unit.generate_helpers import checkpoint, data_dir, link_models, make_home
from tests.unit.grid_helpers import GridChild, SheetChild, sheet_job_path, use_grid


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = make_home(tmp_path, monkeypatch)
    link_models(home)
    return home


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["grid", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def base(home: Path, *more: str) -> list[str]:
    return ["--model", str(checkpoint(home, "anima.safetensors")), "--prompt", "a red cat", *more]


def test_the_job_holds_the_sheet_of_the_whole_grid_and_the_path_is_the_last_line(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "grid"

    code, out, err = run(
        capsys, *base(home, "--out", str(folder), "--x", "seed=1,2", "--y", "steps=5,6")
    )

    assert (code, err) == (0, "")
    sheets = spawner.children[0].job["sheets"]  # type: ignore[attr-defined]
    assert sheets["folder"] == str(folder) and (sheets["tile_width"], sheets["tile_height"]) == (
        512,
        512,
    )
    (sheet,) = sheets["sheets"]
    assert sheet["columns"] == ["seed = 1", "seed = 2"] and sheet["rows"] == [
        "steps = 5",
        "steps = 6",
    ]
    assert "model: anima.safetensors" in sheet["header"][0] and "seed" not in sheet["header"][0]
    assert is_our_sheet((folder / "sheet.jpg").read_bytes())
    assert out.splitlines()[-2:] == [
        f"Grid written: {folder} (4 cells)",
        f"Sheet written: {folder / 'sheet.jpg'}",
    ]


def test_a_z_axis_makes_a_sheet_for_each_value_and_each_is_said(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    folder = home / "grid"

    _, out, _ = run(
        capsys,
        *base(home, "--out", str(folder), "--x", "seed=1,2", "--y", "steps=5,6", "--z", "cfg=3,4"),
    )

    assert out.splitlines()[-2:] == [
        f"Sheet written: {folder / 'sheet_z01.jpg'}",
        f"Sheet written: {folder / 'sheet_z02.jpg'}",
    ]


def test_a_finished_grid_builds_its_sheet_again_without_loading_a_model(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = home / "grid"
    command = base(home, "--out", str(folder), "--x", "seed=1,2")
    use_grid(monkeypatch)
    run(capsys, *command)
    (folder / "sheet.jpg").write_bytes(b"x")  # something that is not a sheet: the script decides
    spawner = use_grid(monkeypatch)

    code, out, err = run(capsys, *command)

    assert (code, err) == (0, "")
    (launch,) = spawner.launches
    arguments = " ".join(launch.arguments)
    assert "generate_grid" not in arguments and "make_sheet" in arguments
    assert "--qwen3" not in arguments and "--vae" not in arguments
    child = spawner.children[0]
    assert isinstance(child, SheetChild) and child.job["folder"] == str(folder)
    assert [s["file_name"] for s in child.job["sheets"]] == ["sheet.jpg"]
    assert len(child.job["sheets"][0]["tiles"]) == 2
    assert (
        not sheet_job_path(launch).exists()
        and sheet_job_path(launch).parent == data_dir(home) / "work"
    )
    assert "no model is loaded" in out
    assert out.splitlines()[-2:] == [
        f"Grid written: {folder} (2 cells)",
        f"Sheet written: {folder / 'sheet.jpg'}",
    ]


def test_a_sheet_that_cannot_be_built_is_a_failure_that_says_what_to_do(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = home / "grid"
    command = base(home, "--out", str(folder), "--x", "seed=1,2")
    use_grid(monkeypatch)
    run(capsys, *command)
    use_grid(monkeypatch, lambda launch: SheetChild(launch, code=1))

    code, out, err = run(capsys, *command)

    assert code == 1 and "Pillow" in err and "Grid written" not in out


def test_a_sheet_script_that_ends_without_saying_what_it_wrote_is_a_failure(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = home / "grid"
    command = base(home, "--out", str(folder), "--x", "seed=1,2")
    use_grid(monkeypatch)
    run(capsys, *command)
    use_grid(monkeypatch, lambda launch: SheetChild(launch, silent=True))

    code, _, err = run(capsys, *command)

    assert code == 1 and "ended without saying" in err and "setup --check" in err


def test_ctrl_c_while_the_sheet_is_built_stops_it_and_says_the_cells_are_safe(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = home / "grid"
    command = base(home, "--out", str(folder), "--x", "seed=1,2")
    use_grid(monkeypatch)
    run(capsys, *command)
    spawner = use_grid(monkeypatch, lambda launch: SheetChild(launch, interrupt=True))

    code, _, err = run(capsys, *command)

    assert code == 130 and "sheet" in err and "same command" in err
    assert spawner.children[0].stopped_with  # type: ignore[attr-defined]
    assert len(list(folder.glob("cell_*.png"))) == 2


def test_when_the_cells_are_written_but_the_sheet_fails_the_message_says_so(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch, lambda launch: GridChild(launch, sheet_fails=True))
    folder = home / "grid"

    code, out, err = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2"))

    assert code == 1 and "No space left" in err
    assert "All 2 cells are written" in err and "build the sheet" in err
    assert "Grid written" not in out and len(list(folder.glob("cell_*.png"))) == 2


def test_the_size_of_the_sheet_data_is_small_whatever_the_grid(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    run(
        capsys,
        *base(home, "--out", str(home / "g"), "--x", "seed=" + ",".join(map(str, range(100)))),
    )

    sheets = spawner.children[0].job["sheets"]  # type: ignore[attr-defined]
    assert len(json.dumps(sheets)) < 20000
