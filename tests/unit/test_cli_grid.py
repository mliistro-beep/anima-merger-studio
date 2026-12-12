"""`grid`: a run with a fake child process, from the command line to the folder of cells."""

import json
import os
from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.cli_generate_plan import Hooks
from anima_merger.preview.grid_folder import GRID_FILE
from anima_merger.preview.grid_lock import GRID_LOCK
from anima_merger.preview.run_process import KILL_GRACE_S
from tests.unit.generate_helpers import NOW, checkpoint, data_dir, link_models, lora, make_home
from tests.unit.grid_helpers import GridChild, job_path, use_grid


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = make_home(tmp_path, monkeypatch)
    link_models(home)
    return home


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["grid", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def base(home: Path, *more: str, name: str = "anima.safetensors", blocks: int = 28) -> list[str]:
    return ["--model", str(checkpoint(home, name, blocks)), "--prompt", "a red cat", *more]


def cell_settings(job: dict[str, object], index: int) -> dict[str, object]:
    cells = job["cells"]
    return json.loads(cells[index]["png_settings"])  # type: ignore[index, no-any-return]


def test_a_grid_is_made_in_the_folder_with_one_image_per_value(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "grid"

    code, out, err = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2,3"))

    assert (code, err) == (0, "")
    assert sorted(path.name for path in folder.iterdir()) == [
        "cell_01.png", "cell_02.png", "cell_03.png", GRID_FILE, "sheet.jpg",
    ]  # fmt: skip
    assert "Grid: 3 cells" in out and "x: seed = 1, 2, 3" in out
    assert "Model loads: 1" in out and "Estimated time: about" in out and "probabile" in out
    assert "Memory profile in use: standard" in out and "Cell 2/3 written: cell_02.png" in out
    assert "Cell 2/3\n" not in out and "Image written" not in out
    assert out.splitlines()[-2:] == [
        f"Grid written: {folder} (3 cells)",
        f"Sheet written: {folder / 'sheet.jpg'}",
    ]
    assert len(spawner.launches) == 1


def test_the_job_file_is_private_holds_every_cell_and_is_removed_at_the_end(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "grid"

    run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2", "--y", "steps=5,6"))

    child = spawner.children[0]
    assert isinstance(child, GridChild) and child.job_mode == "0o600"
    assert child.job["total"] == 4 and len(child.job["cells"]) == 4
    assert child.job["cells"][3]["output"] == str(folder / "cell_02-02.png")
    assert child.job["cells"][3]["request"]["seed"] == 2
    assert child.job["cells"][3]["request"]["steps"] == 6
    assert len(child.job["stamps"]) == 1
    assert job_path(spawner.launches[0]).parent == data_dir(home) / "work"
    assert not job_path(spawner.launches[0]).exists()


def test_each_cell_has_its_own_metadata_with_only_its_own_hashes(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    one = checkpoint(home, "one.safetensors")
    two = checkpoint(home, "two.safetensors", 40)

    code, _, _ = run(
        capsys, "--model", str(one), "--prompt", "p", "--out", str(home / "g"),
        "--x", f"model={one},{two}", "--y", "seed=7,8",
    )  # fmt: skip

    assert code == 0
    job = spawner.children[0].job  # type: ignore[attr-defined]
    first, last = cell_settings(job, 0), cell_settings(job, 3)
    assert first["request"]["seed"] == 7 and last["request"]["seed"] == 8  # type: ignore[index]
    assert set(first["sha256"]) == {"one.safetensors"}  # type: ignore[call-overload]
    assert set(last["sha256"]) == {"two.safetensors"}  # type: ignore[call-overload]
    assert last["request"]["checkpoint"] == "two.safetensors"  # type: ignore[index]
    assert "--png_" not in " ".join(spawner.launches[0].arguments)
    assert str(home) not in job["cells"][0]["png_settings"] + job["cells"][0]["png_parameters"]


def test_no_hash_leaves_the_hashes_out_of_every_cell(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    monkeypatch.setattr("anima_merger.cli_grid.hash_paths", lambda paths: pytest.fail("hashed"))

    code, _, _ = run(capsys, *base(home, "--x", "seed=1,2", "--no-hash", "--out", str(home / "g")))

    assert code == 0 and "sha256" not in cell_settings(spawner.children[0].job, 0)  # type: ignore[attr-defined]


def test_without_out_a_new_folder_is_made_in_the_generated_folder(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    code, out, _ = run(capsys, *base(home, "--x", "seed=1,2"))

    folder = data_dir(home) / "generated" / "grid_anima_20261115-103005"
    assert code == 0 and (folder / "cell_02.png").is_file() and (folder / GRID_FILE).is_file()
    assert f"Grid folder: {folder} (new)" in out


def test_the_cells_show_their_loads_and_a_strength_axis_makes_one_per_value(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    style = lora(home, "style.safetensors")

    code, out, _ = run(
        capsys, *base(home, "--lora", str(style), "--x", "strength1=0.4,0.8", "--y", "seed=1,2,3"),
        "--check",
    )  # fmt: skip

    assert code == 0 and "Model loads: 2" in out


def test_check_says_what_would_be_made_and_starts_and_writes_nothing(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    monkeypatch.setattr("anima_merger.cli_grid.hash_paths", lambda paths: pytest.fail("hashed"))
    folder = home / "grid"

    code, out, _ = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2", "--check"))

    assert code == 0 and "(--check)" in out and "Memory profile: standard" in out
    assert spawner.launches == [] and not folder.exists()
    assert not (data_dir(home) / "work").exists()


def test_check_with_a_problem_is_exit_1(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    monkeypatch.setattr("anima_merger.cli_generate_plan.install_pending", lambda *a: True)

    code, out, err = run(capsys, *base(home, "--x", "seed=1,2", "--check"))

    assert code == 1 and "anima-merger setup" in err and "cannot be made yet" in out


def test_check_with_a_folder_that_cannot_be_made_reports_it_without_looking_at_a_lock(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    folder = home / "nodir" / "grid"

    code, out, err = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2", "--check"))

    assert code == 1 and "does not exist" in err and "cannot be made yet" in out


def test_a_problem_stops_the_run_before_anything_starts(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    monkeypatch.setattr("anima_merger.cli_generate_plan.install_pending", lambda *a: True)
    folder = home / "grid"

    code, _, err = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2"))

    assert code == 1 and "The grid was not made because of the problems above" in err
    assert spawner.launches == [] and not folder.exists()


def test_a_value_outside_the_limits_is_a_usage_error_naming_it(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    code, _, err = run(capsys, *base(home, "--x", "steps=10,9999"))

    assert code == 2 and "steps" in err and spawner.launches == []


def test_the_prompt_axis_replaces_the_text_in_every_cell(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    run(capsys, *base(home, "--x", "prompt=red,blue", "--out", str(home / "g")))

    job = spawner.children[0].job  # type: ignore[attr-defined]
    assert [c["request"]["prompt"] for c in job["cells"]] == ["a red cat", "a blue cat"]


def test_a_second_run_resumes_and_makes_only_the_missing_cells(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = home / "grid"
    command = [*base(home, "--out", str(folder), "--x", "seed=1,2,3")]
    use_grid(monkeypatch, lambda launch: GridChild(launch, fail_after=1))
    code, _, err = run(capsys, *command)
    assert code == 1
    assert "1 of 3 cells are written" in err and "same command" in err
    assert sorted(p.name for p in folder.glob("*.png")) == ["cell_01.png"]
    spawner = use_grid(monkeypatch)

    code, out, _ = run(capsys, *command)

    assert code == 0
    assert [c["number"] for c in spawner.children[0].job["cells"]] == [2, 3]  # type: ignore[attr-defined]
    assert spawner.children[0].job["total"] == 3  # type: ignore[attr-defined]
    assert "(resumes: 1 of 3 cells already written)" in out
    assert "Cell 2/3\n" not in out and "Image written" not in out
    assert out.splitlines()[-2:] == [
        f"Grid written: {folder} (3 cells)",
        f"Sheet written: {folder / 'sheet.jpg'}",
    ]


def test_a_grid_that_is_complete_loads_no_model_and_builds_its_sheet_again(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = home / "grid"
    command = [*base(home, "--out", str(folder), "--x", "seed=1,2")]
    use_grid(monkeypatch)
    run(capsys, *command)
    spawner = use_grid(monkeypatch)

    code, out, _ = run(capsys, *command)

    assert code == 0 and "--grid_job" not in spawner.launches[0].arguments
    assert "already written" in out and f"Grid written: {folder} (2 cells)" in out


def test_another_definition_in_the_folder_is_refused_and_nothing_is_changed(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = home / "grid"
    use_grid(monkeypatch)
    run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2"))
    before = sorted(p.name for p in folder.iterdir())
    spawner = use_grid(monkeypatch)

    code, _, err = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2,3"))

    assert code == 1 and "another folder" in err
    assert spawner.launches == [] and sorted(p.name for p in folder.iterdir()) == before


def test_an_unfinished_image_of_an_earlier_run_stops_the_resume(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = home / "grid"
    command = [*base(home, "--out", str(folder), "--x", "seed=1,2")]
    use_grid(monkeypatch, lambda launch: GridChild(launch, fail_after=1))
    run(capsys, *command)
    (folder / "cell_02.png.partial").write_bytes(b"theirs")
    spawner = use_grid(monkeypatch)

    code, _, err = run(capsys, *command)

    assert code == 1 and "cell_02.png.partial" in err and spawner.launches == []
    assert (folder / "cell_02.png.partial").read_bytes() == b"theirs"


def test_ctrl_c_keeps_the_finished_cells_removes_the_unfinished_one_and_says_how_to_resume(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = home / "grid"
    spawner = use_grid(monkeypatch, lambda launch: GridChild(launch, interrupt_after=1))

    code, _, err = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2,3"))

    assert code == 130
    assert "1 of 3 cells are written" in err and "same command" in err
    assert sorted(p.name for p in folder.glob("cell_*")) == ["cell_01.png"]
    assert spawner.children[0].stopped_with == [KILL_GRACE_S]  # type: ignore[attr-defined]
    assert not job_path(spawner.launches[0]).exists()


def test_an_image_that_could_not_take_its_name_is_kept_and_said(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = home / "grid"
    use_grid(monkeypatch, lambda launch: GridChild(launch, keep=2))

    code, _, err = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2,3"))

    assert code == 1 and "cell_02.png.partial" in err and "not deleted" in err
    assert (folder / "cell_02.png.partial").read_bytes().startswith(b"png:")
    assert (folder / "cell_02.png").read_bytes() == b"theirs"


def test_a_script_that_ends_without_the_images_says_what_it_reported(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch, lambda launch: GridChild(launch, fail_after=0))

    code, _, err = run(capsys, *base(home, "--out", str(home / "g"), "--x", "seed=1,2"))

    assert code == 1 and "out of disk" in err and "0 of 2 cells are written" in err


def test_the_job_file_is_removed_when_the_script_cannot_be_started(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(launch: object) -> GridChild:
        raise OSError("no")

    use_grid(monkeypatch, refuse)

    code, _, _ = run(capsys, *base(home, "--out", str(home / "g"), "--x", "seed=1,2"))

    assert code == 1
    assert list((data_dir(home) / "work").iterdir()) == []


def test_old_job_files_of_earlier_runs_are_swept(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    work = data_dir(home) / "work"
    work.mkdir(parents=True)
    old = work / "grid-old.json"
    old.write_text("{}")
    past = old.stat().st_mtime - 3 * 24 * 3600
    os.utime(old, (past, past))

    run(capsys, *base(home, "--out", str(home / "g"), "--x", "seed=1,2"))

    assert not old.exists()


def test_the_profile_is_chosen_for_the_model_with_the_most_blocks(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    small = checkpoint(home, "small.safetensors", 28)
    big = checkpoint(home, "big.safetensors", 40)

    run(
        capsys, "--model", str(small), "--prompt", "p", "--out", str(home / "g"), "--no-hash",
        "--x", f"model={small},{big}",
    )  # fmt: skip

    arguments = spawner.launches[0].arguments
    profiles = json.loads(arguments[arguments.index("--profiles") + 1])
    assert profiles[0]["ram_mib"] == 4150 + 1  # latents: 2 cells


def test_a_model_of_the_axis_that_is_not_a_checkpoint_is_a_problem(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    bad = home / "bad.safetensors"
    bad.write_bytes(b"not a model")
    model = checkpoint(home)

    code, _, err = run(
        capsys, "--model", str(model), "--prompt", "p", "--x", f"model={model},{bad}", "--check"
    )

    assert code == 1 and "bad.safetensors" in err and spawner.launches == []


def test_the_loras_are_checked_against_every_model_of_the_axis(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    small = checkpoint(home, "small.safetensors", 28)
    big = checkpoint(home, "big.safetensors", 40)
    style = lora(home, "style.safetensors", blocks=28)

    code, _, err = run(
        capsys, "--model", str(small), "--prompt", "p", "--lora", str(style),
        "--x", f"model={small},{big}", "--check",
    )  # fmt: skip

    assert code == 1 and "big.safetensors" in err and "was made for 28 blocks" in err


def merge_base(home: Path, *more: str) -> list[str]:
    first = checkpoint(home, "a.safetensors")
    second = checkpoint(home, "b.safetensors")
    return ["--merge", str(first), str(second), "--prompt", "a cat", *more]


def test_the_weight_axis_makes_a_merge_and_a_load_for_each_value(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    code, out, _ = run(
        capsys, *merge_base(home, "--x", "weight=0.2,0.8", "--y", "seed=1,2"),
        "--out", str(home / "g"), "--no-hash",
    )  # fmt: skip

    assert code == 0 and "Model loads: 2" in out
    job = spawner.children[0].job  # type: ignore[attr-defined]
    weights = [c["request"]["merge"]["weights"] for c in job["cells"]]
    assert weights == ["global=0.2", "global=0.8", "global=0.2", "global=0.8"]
    assert len(job["stamps"]) == 2  # the two sources, once each
    assert "temporary merge of a + b" in job["cells"][0]["png_parameters"]


def test_the_merge_is_not_blamed_when_the_latents_make_the_ram_short(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1 MiB of latents for the two cells is what does not fit, with the merge or without it
    use_grid(monkeypatch)
    monkeypatch.setattr(
        "anima_merger.cli_grid._HOOKS", Hooks(lambda: NOW, lambda _i: 4000, lambda: 6400 + 1024)
    )

    code, _, err = run(capsys, *merge_base(home, "--x", "weight=0.2,0.8"), "--check")

    assert code == 1
    assert "Not enough free system RAM" in err and "MERGED.safetensors" not in err


def test_a_merge_of_the_grid_that_fails_its_checks_is_a_problem_and_a_warning_is_said(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    real = __import__("anima_merger.cli_grid_plan", fromlist=["x"]).prepare_merge_use
    calls: list[str] = []

    def fake(use: object) -> object:
        setup = real(use)
        calls.append("x")
        if len(calls) == 2:
            return type(
                "S", (), {"problems": ("merge says no",), "warnings": ("careful (probabile)",)}
            )()
        return setup

    monkeypatch.setattr("anima_merger.cli_grid_plan.prepare_merge_use", fake)

    code, _, err = run(capsys, *merge_base(home, "--x", "weight=0.2,0.8"), "--check")

    assert code == 1 and "merge says no" in err and "careful (probabile)" in err


def test_a_merge_that_cannot_be_read_is_a_problem(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    real = __import__("anima_merger.cli_grid_plan", fromlist=["x"]).prepare_merge_use
    calls: list[str] = []

    def fake(use: object) -> object:
        calls.append("x")
        if len(calls) == 2:
            raise OSError("gone")
        return real(use)

    monkeypatch.setattr("anima_merger.cli_grid_plan.prepare_merge_use", fake)

    code, _, err = run(capsys, *merge_base(home, "--x", "weight=0.2,0.8"), "--check")

    assert code == 1 and "A merge of the grid cannot be made" in err


def test_a_folder_that_cannot_be_used_is_a_problem_before_anything_starts(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    code, _, err = run(
        capsys, *base(home, "--x", "seed=1,2", "--out", str(home / "missing" / "grid"))
    )

    assert code == 1 and "does not exist" in err and spawner.launches == []


def test_a_grid_file_that_cannot_be_written_stops_the_run_before_the_script(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.preview.grid_folder import GridFolderError

    spawner = use_grid(monkeypatch)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise GridFolderError("the grid file cannot be written")

    monkeypatch.setattr("anima_merger.cli_grid.write_grid_file", refuse)

    code, _, err = run(capsys, *base(home, "--x", "seed=1,2", "--out", str(home / "g")))

    assert code == 1 and "cannot be written" in err and spawner.launches == []
    assert list((data_dir(home) / "work").iterdir()) == []  # the job file was removed


def test_the_lora_notes_and_the_hashes_are_in_the_summary(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    style = lora(home, "style.safetensors")

    code, out, _ = run(capsys, *base(home, "--lora", str(style), "--x", "seed=1,2", "--check"))

    assert code == 0 and "LoRA 1: style.safetensors" in out


def test_an_unfinished_image_that_cannot_be_removed_is_warned_about(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch, lambda launch: GridChild(launch, interrupt_after=0))
    monkeypatch.setattr(
        "anima_merger.cli_grid.remove_unfinished", lambda output, created, kept: output
    )

    code, _, err = run(capsys, *base(home, "--x", "seed=1,2", "--out", str(home / "g")))

    assert code == 130 and "could not be removed" in err


def test_an_existing_empty_folder_is_used_and_said(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    folder = home / "grid"
    folder.mkdir()

    code, out, _ = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2", "--check"))

    assert code == 0 and f"Grid folder: {folder} (exists, empty of cells)" in out


def test_a_value_that_gets_past_the_axis_checks_is_still_a_usage_error(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    monkeypatch.setattr("anima_merger.cli_grid_parser.check_axes", lambda *_a, **_k: None)

    code, out, err = run(capsys, *base(home, "--out", str(home / "g"), "--x", "seed=--5,1"))

    assert code == 2 and "whole number" in err and "Traceback" not in err
    assert spawner.launches == [] and not (home / "g").exists()


def lock_file(folder: Path, pid: object, host: str | None = None) -> Path:
    import socket

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / GRID_LOCK
    path.write_text(json.dumps({"pid": pid, "host": host or socket.gethostname()}))
    return path


def test_the_lock_is_taken_before_the_job_and_grid_json_and_removed_at_the_end(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    def child(launch):  # type: ignore[no-untyped-def]
        seen.append(sorted(p.name for p in folder.iterdir()))
        return GridChild(launch)

    use_grid(monkeypatch, child)
    folder = home / "grid"

    code, _, _ = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2"))

    assert code == 0 and seen[0] == [GRID_FILE, GRID_LOCK]
    assert GRID_LOCK not in [p.name for p in folder.iterdir()]


def test_a_live_lock_refuses_the_run_before_hashing_or_loading(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    monkeypatch.setattr("anima_merger.cli_grid.hash_paths", lambda paths: pytest.fail("hashed"))
    folder = home / "grid"
    lock_file(folder, os.getpid())

    code, _, err = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2"))

    assert code == 1 and f"another run is working on this folder (PID {os.getpid()})" in err
    assert "Wait for it" in err and spawner.launches == []
    assert sorted(p.name for p in folder.iterdir()) == [GRID_LOCK]


def test_a_stale_lock_is_replaced_and_the_grid_is_made(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    def gone(pid: int, sig: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr("anima_merger.preview.grid_lock.os.kill", gone)
    folder = home / "grid"
    lock_file(folder, 99)

    code, _, _ = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2"))

    assert code == 0 and (folder / "cell_01.png").exists()
    assert not (folder / GRID_LOCK).exists()


def test_an_unusable_lock_is_refused_naming_the_file(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "grid"
    lock_file(folder, 99, host="another-host")

    code, _, err = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2"))

    assert code == 1 and GRID_LOCK in err and "Remove it if no other run is active" in err
    assert spawner.launches == []


def test_the_lock_is_removed_after_a_failure_and_after_ctrl_c(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch, lambda launch: GridChild(launch, fail_after=1))
    folder = home / "grid"
    assert run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2"))[0] == 1
    assert not (folder / GRID_LOCK).exists()

    other = home / "grid2"
    use_grid(monkeypatch, lambda launch: GridChild(launch, interrupt_after=1))
    assert run(capsys, *base(home, "--out", str(other), "--x", "seed=1,2"))[0] == 130
    assert not (other / GRID_LOCK).exists()


def test_a_sheet_only_run_takes_the_lock_too(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    folder = home / "grid"
    args = base(home, "--out", str(folder), "--x", "seed=1,2")
    assert run(capsys, *args)[0] == 0
    (folder / "sheet.jpg").unlink()
    lock_file(folder, os.getpid())

    code, _, err = run(capsys, *args)

    assert code == 1 and "another run is working on this folder" in err
    assert not (folder / "sheet.jpg").exists()


def test_check_takes_no_lock_and_notes_a_live_run_without_counting_it_as_a_problem(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    folder = home / "grid"
    path = lock_file(folder, os.getpid())

    code, out, _ = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1,2", "--check"))

    assert code == 0 and f"in use by another run (PID {os.getpid()})" in out
    assert sorted(p.name for p in folder.iterdir()) == [GRID_LOCK] and path.exists()


def test_check_without_a_lock_writes_nothing_and_says_nothing_of_it(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    code, out, _ = run(capsys, *base(home, "--out", str(home / "g"), "--x", "seed=1", "--check"))

    assert code == 0 and "in use" not in out and not (home / "g").exists()


def test_check_reports_an_unusable_lock_as_a_problem(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    folder = home / "grid"
    lock_file(folder, 99, host="another-host")

    code, out, err = run(capsys, *base(home, "--out", str(folder), "--x", "seed=1", "--check"))

    assert code == 1 and GRID_LOCK in err and "1 problem" in out
