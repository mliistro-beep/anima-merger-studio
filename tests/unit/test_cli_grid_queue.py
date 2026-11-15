"""`grid --queue`: the lines are checked first, the grids run one after the other, one that fails
does not stop the next, and Ctrl+C stops the whole queue."""

import json
import os
import socket
from pathlib import Path

import pytest

from anima_merger.cli import main
from tests.unit.generate_helpers import checkpoint, link_models, make_home
from tests.unit.grid_helpers import GridChild, SheetChild, child_of, use_grid


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = make_home(tmp_path, monkeypatch)
    link_models(home)
    return home


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["grid", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def grid_line(home: Path, name: str, *more: str, axis: str = "seed=1,2") -> str:
    model = checkpoint(home, "anima.safetensors")
    return f'--model {model} --prompt "a red cat" --x {axis} --out {home / name} {" ".join(more)}'


def queue(home: Path, *lines: str, name: str = "q.txt") -> Path:
    path = home / name
    path.write_text("\n".join(lines) + "\n")
    return path


def cells(home: Path, name: str) -> list[str]:
    return sorted(p.name for p in (home / name).glob("cell_*.png"))


def test_the_grids_run_one_after_the_other_in_the_order_of_the_file(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    path = queue(
        home, "# two grids", grid_line(home, "a"), "", grid_line(home, "b", axis="seed=3,4,5")
    )

    code, out, err = run(capsys, "--queue", str(path))

    assert (code, err) == (0, "")
    assert cells(home, "a") == ["cell_01.png", "cell_02.png"] and len(cells(home, "b")) == 3
    assert [c.job["cells"][0]["output"] for c in spawner.children] == [  # type: ignore[attr-defined]
        str(home / "a" / "cell_01.png"), str(home / "b" / "cell_01.png"),
    ]  # fmt: skip
    assert f"[1/2] {path}, line 2: 2 cells, 2 to make" in out
    assert f"[2/2] {path}, line 4: 3 cells, 3 to make" in out
    assert "Estimated time for the whole queue: about" in out and "probabile" in out
    assert "Queue finished: 2 grids, 2 done, 0 incomplete, 0 failed" in out
    assert f"done: {path}, line 2 (2 of 2 cells written)" in out


def test_check_with_a_queue_lists_the_grids_and_stops(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    path = queue(home, grid_line(home, "a"), grid_line(home, "b"))

    code, out, _ = run(capsys, "--queue", str(path), "--check")

    assert code == 0 and spawner.launches == []
    assert "[2/2]" in out and "Nothing was hashed, written or started (--check)" in out
    assert not (home / "a").exists() and not (home / "b").exists()


def test_a_line_without_out_is_refused_with_its_number_and_nothing_starts(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    model = checkpoint(home, "anima.safetensors")
    path = queue(home, grid_line(home, "a"), f"--model {model} --prompt p --x seed=1,2")

    code, out, err = run(capsys, "--queue", str(path))

    assert code == 2 and spawner.launches == [] and not (home / "a").exists()
    assert f"{path}, line 2: " in err and "--out" in err and "own --out folder" in err
    assert "Queue not started" in err


def test_every_line_is_checked_and_every_problem_is_listed_before_anything_starts(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    path = queue(
        home,
        grid_line(home, "a"),
        grid_line(home, "b", axis="colour=1,2"),
        grid_line(home, "c", "--bogus"),
    )

    code, _, err = run(capsys, "--queue", str(path))

    assert code == 2 and spawner.launches == []
    assert f"{path}, line 2: " in err and "unknown axis" in err
    assert f"{path}, line 3: " in err and "--bogus" in err


def test_a_quote_that_is_not_closed_stops_before_any_line_is_planned(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    path = queue(home, grid_line(home, "a"), "--prompt 'oops")

    code, out, err = run(capsys, "--queue", str(path))

    assert code == 2 and spawner.launches == [] and out == ""
    assert f"{path}, line 2: " in err and "quote" in err


def test_a_value_the_request_cannot_take_names_the_line(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    path = queue(home, grid_line(home, "a", axis="steps=0,5"))

    code, _, err = run(capsys, "--queue", str(path))

    assert code == 2 and f"{path}, line 1: " in err


def test_a_model_that_cannot_be_used_names_the_line_and_stops_everything(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    path = queue(
        home, f"--model {home / 'missing.safetensors'} --prompt p --x seed=1 --out {home / 'a'}"
    )

    code, _, err = run(capsys, "--queue", str(path))

    assert code == 1 and spawner.launches == [] and f"{path}, line 1: " in err


def test_the_problems_of_a_grid_are_listed_with_its_line(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    (home / "a").mkdir()
    (home / "a" / "notes.txt").write_text("mine")
    path = queue(home, grid_line(home, "b"), grid_line(home, "a"))

    code, out, err = run(capsys, "--queue", str(path))

    assert code == 1 and spawner.launches == [] and not (home / "b").exists()
    assert f"{path}, line 2: " in err and "not a grid" in err
    assert "Queue not started" in err and "[1/2]" in out


def test_two_lines_with_the_same_folder_are_refused(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    path = queue(home, grid_line(home, "a"), grid_line(home, "a", axis="seed=7,8"))

    code, _, err = run(capsys, "--queue", str(path))

    assert code == 1 and spawner.launches == []
    assert f"{path}, line 2: " in err and f"{path}, line 1" in err and "same folder" in err


def test_a_grid_that_fails_does_not_stop_the_next_one_and_the_exit_code_says_so(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(launch):  # type: ignore[no-untyped-def]
        first = not spawner.launches[:-1]
        return GridChild(launch, fail_after=1 if first else None)

    spawner = use_grid(monkeypatch, child)
    path = queue(
        home,
        grid_line(home, "a", axis="seed=1,2,3"),
        grid_line(home, "b"),
        grid_line(home, "c", axis="seed=5"),
    )

    code, out, err = run(capsys, "--queue", str(path))

    assert code == 1 and cells(home, "b") == ["cell_01.png", "cell_02.png"]
    assert "out of disk" in err
    assert "Queue finished: 3 grids, 2 done, 1 incomplete, 0 failed" in out
    assert f"incomplete: {path}, line 1 (1 of 3 cells written)" in out


def test_a_grid_that_wrote_nothing_is_failed(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch, lambda launch: GridChild(launch, fail_after=0))
    path = queue(home, grid_line(home, "a"))

    code, out, _ = run(capsys, "--queue", str(path))

    assert code == 1 and f"failed: {path}, line 1 (0 of 2 cells written)" in out
    assert "Queue finished: 1 grid, 0 done, 0 incomplete, 1 failed" in out


def test_ctrl_c_stops_the_whole_queue_and_the_written_cells_stay(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch, lambda launch: GridChild(launch, interrupt_after=1))
    path = queue(home, grid_line(home, "a", axis="seed=1,2,3"), grid_line(home, "b"))

    code, out, err = run(capsys, "--queue", str(path))

    assert code == 130 and len(spawner.launches) == 1 and not (home / "b").exists()
    assert cells(home, "a") == ["cell_01.png"]
    assert "Queue stopped at grid 1 of 2" in err and "same command" in err
    assert "Queue finished" not in out
    assert "Queue stopped: 1 grid, 0 done, 1 incomplete, 0 failed" in out
    assert f"incomplete: {path}, line 1 (1 of 3 cells written)" in out


def test_ctrl_c_in_the_second_grid_lists_the_first_as_done_and_the_second_as_incomplete(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[object] = []

    def child(launch):  # type: ignore[no-untyped-def]
        made.append(launch)
        return GridChild(launch, interrupt_after=1) if len(made) == 2 else child_of(launch)

    use_grid(monkeypatch, child)
    path = queue(home, grid_line(home, "a"), grid_line(home, "b"))

    code, out, err = run(capsys, "--queue", str(path))

    assert code == 130 and "Queue stopped at grid 2 of 2" in err
    assert "Queue stopped: 2 grids, 1 done, 1 incomplete, 0 failed" in out
    assert f"done: {path}, line 1 (2 of 2 cells written)" in out
    assert f"incomplete: {path}, line 2 (1 of 2 cells written)" in out


def test_ctrl_c_before_the_script_starts_also_stops_the_queue(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    def interrupt(paths: object) -> dict[Path, str]:
        raise KeyboardInterrupt

    monkeypatch.setattr("anima_merger.cli_grid.hash_paths", interrupt)
    path = queue(home, grid_line(home, "a"), grid_line(home, "b"))

    code, _, err = run(capsys, "--queue", str(path))

    assert code == 130 and "cancelled before any image of it was made" in err
    assert "Queue stopped at grid 1 of 2" in err


def test_running_the_same_queue_again_skips_the_grids_that_are_complete_and_resumes_the_rest(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = queue(home, grid_line(home, "a"), grid_line(home, "b", axis="seed=1,2,3"))
    launches: list[object] = []

    def interrupt_the_second(launch):  # type: ignore[no-untyped-def]
        launches.append(launch)
        return GridChild(launch, interrupt_after=1 if len(launches) == 2 else None)

    use_grid(monkeypatch, interrupt_the_second)
    run(capsys, "--queue", str(path))
    spawner = use_grid(monkeypatch)

    code, out, _ = run(capsys, "--queue", str(path))

    assert code == 0 and len(spawner.launches) == 1  # a was made before; only b runs
    assert [c["number"] for c in spawner.children[0].job["cells"]] == [2, 3]  # type: ignore[attr-defined]
    assert len(cells(home, "a")) == 2 and len(cells(home, "b")) == 3
    assert "This grid is already complete, with its sheet: skipped" in out
    assert "Queue finished: 2 grids, 2 done" in out


def test_a_complete_grid_with_its_sheet_is_skipped_without_starting_anything(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    path = queue(home, grid_line(home, "a"))
    run(capsys, "--queue", str(path))
    spawner = use_grid(monkeypatch)

    code, out, _ = run(capsys, "--queue", str(path))

    assert code == 0 and spawner.launches == []
    assert "already complete, with its sheet" in out


def test_a_complete_grid_whose_sheet_is_missing_builds_the_sheet_only(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    path = queue(home, grid_line(home, "a"))
    run(capsys, "--queue", str(path))
    (home / "a" / "sheet.jpg").unlink()
    spawner = use_grid(monkeypatch)

    code, out, _ = run(capsys, "--queue", str(path))

    assert code == 0 and len(spawner.launches) == 1
    assert isinstance(spawner.children[0], SheetChild)
    assert (home / "a" / "sheet.jpg").is_file()
    assert f"Sheet written: {home / 'a' / 'sheet.jpg'}" in out


def test_a_sheet_that_fails_to_build_is_a_failure_of_that_grid_only(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    path = queue(home, grid_line(home, "a"), grid_line(home, "b"))
    run(capsys, "--queue", str(path))
    for name in ("a", "b"):
        (home / name / "sheet.jpg").unlink()
    launches: list[object] = []

    def child(launch):  # type: ignore[no-untyped-def]
        launches.append(launch)
        return SheetChild(launch, code=1) if len(launches) == 1 else child_of(launch)

    use_grid(monkeypatch, child)

    code, out, err = run(capsys, "--queue", str(path))

    assert code == 1 and "Pillow" in err and (home / "b" / "sheet.jpg").is_file()
    assert "Queue finished: 2 grids, 1 done, 1 incomplete, 0 failed" in out
    assert f"incomplete: {path}, line 1 (2 of 2 cells written, the sheet is missing)" in out


def test_no_hash_on_the_command_line_applies_to_every_line(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    path = queue(home, grid_line(home, "a"), grid_line(home, "b"))

    code, _, _ = run(capsys, "--queue", str(path), "--no-hash")

    assert code == 0
    for child in spawner.children:
        settings = json.loads(child.job["cells"][0]["png_settings"])  # type: ignore[attr-defined]
        assert "sha256" not in settings


def test_several_files_make_one_queue(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    one = queue(home, grid_line(home, "a"), name="one.txt")
    two = queue(home, grid_line(home, "b"), name="two.txt")

    code, out, _ = run(capsys, "--queue", str(one), str(two))

    assert code == 0 and f"[2/2] {two}, line 1" in out


@pytest.mark.parametrize(
    "extra",
    [["--x", "seed=1,2"], ["--model", "/m/a.safetensors"], ["--out", "/g"], ["--prompt", "p"]],
)
def test_the_queue_cannot_be_mixed_with_the_options_of_a_grid(
    capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    code, out, err = run(capsys, "--queue", "q.txt", *extra)

    assert code == 2 and out == "" and extra[0] in err and "--queue" in err and "only" in err


def test_a_queue_file_that_cannot_be_read_is_a_clear_error(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    code, _, err = run(capsys, "--queue", str(home / "nothing.txt"))

    assert code == 2 and "queue file cannot be read" in err and "Check the name" in err


def test_too_many_grids_are_refused_before_anything_is_read_further(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    path = queue(home, *(f"--out {home / f'g{n}'}" for n in range(51)))

    code, _, err = run(capsys, "--queue", str(path))

    assert code == 2 and "line 51" in err and "at most 50" in err


def test_the_grid_command_without_a_queue_still_needs_a_model_and_a_prompt(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _, err = run(capsys, "--x", "seed=1,2")

    assert code == 2 and "--model" in err and "--queue" in err
    code, _, err = run(capsys, "--model", "/m/a.safetensors", "--x", "seed=1,2")
    assert code == 2 and "--prompt" in err


def test_a_folder_that_cannot_be_made_is_a_problem_of_its_line_and_the_others_are_still_checked(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    model = checkpoint(home, "anima.safetensors")
    path = queue(
        home,
        f"--model {model} --prompt p --x seed=1 --out {home / 'nodir' / 'g'}",
        grid_line(home, "b"),
    )

    code, out, err = run(capsys, "--queue", str(path))

    assert code == 1 and spawner.launches == []
    assert f"{path}, line 1: " in err and "does not exist" in err and "[2/2]" in out


def test_check_inside_a_queue_line_is_refused_with_the_line_and_what_to_do(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    path = queue(home, grid_line(home, "a"), grid_line(home, "b", "--check"))

    code, _, err = run(capsys, "--queue", str(path))

    assert code == 2 and spawner.launches == [] and not (home / "a").exists()
    assert f"{path}, line 2: " in err and "grid --queue FILE --check" in err


def test_a_sheet_that_is_not_ours_is_never_taken_for_the_sheet_of_a_complete_grid(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    path = queue(home, grid_line(home, "a"), grid_line(home, "b"))
    run(capsys, "--queue", str(path))
    (home / "a" / "sheet.jpg").write_bytes(b"a photo of the user")
    spawner = use_grid(monkeypatch)

    code, out, err = run(capsys, "--queue", str(path))

    assert code == 1 and spawner.launches == []
    assert str(home / "a" / "sheet.jpg") in err and "Move or rename it" in err
    assert (home / "a" / "sheet.jpg").read_bytes() == b"a photo of the user"
    assert "already complete" in out and "Queue finished: 2 grids, 1 done" in out


def test_a_grid_whose_folder_is_in_use_fails_and_the_queue_goes_on(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    busy = home / "a"
    busy.mkdir()
    (busy / "grid.lock").write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname()}))
    path = queue(home, grid_line(home, "a"), grid_line(home, "b"))

    code, out, err = run(capsys, "--queue", str(path))

    assert code == 1 and cells(home, "b") == ["cell_01.png", "cell_02.png"]
    assert "another run is working on this folder" in err
    assert "Queue finished: 2 grids, 1 done, 0 incomplete, 1 failed" in out
