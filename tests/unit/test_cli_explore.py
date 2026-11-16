"""`explore`: a run with a fake child process, from the command line to the folder of cells."""

import json
from pathlib import Path
from typing import Any

import pytest

from anima_merger.cli import main
from anima_merger.preview.explore_files import EXPLORE_FILE, EXPLORE_MARK
from anima_merger.preview.explore_seeds import weight_seeds
from anima_merger.preview.grid_folder import GRID_FILE
from anima_merger.preview.merge_build import MERGE_PRECISION
from tests.unit.generate_helpers import checkpoint, link_models, lora, make_home
from tests.unit.grid_helpers import GridChild, use_grid

SEED = 77


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = make_home(tmp_path, monkeypatch)
    link_models(home)
    return home


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["explore", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def base(home: Path, *more: str, names: tuple[str, str] = ("a", "b")) -> list[str]:
    first = checkpoint(home, f"{names[0]}.safetensors")
    second = checkpoint(home, f"{names[1]}.safetensors")
    return ["--merge", str(first), str(second), "--prompt", "a red cat", *more]


def job_requests(child: object) -> list[Any]:
    assert isinstance(child, GridChild)
    return [cell["request"] for cell in child.job["cells"]]


def test_the_cells_are_the_same_merge_with_a_weight_seed_each(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "run"

    code, out, err = run(
        capsys, *base(home, "--out", str(folder), "--explore-seed", str(SEED), "--no-hash")
    )

    seeds = weight_seeds(SEED, 8)
    assert (code, err) == (0, "")
    assert sorted(p.name for p in folder.iterdir()) == [
        *(f"cell_0{n}.png" for n in range(1, 9)), EXPLORE_FILE, GRID_FILE, "sheet.jpg",
    ]  # fmt: skip
    assert f"Explore seed: {SEED}" in out and "--explore-seed 77" in out
    assert "Grid: 8 cells (8)" in out and "Model loads: 8" in out
    assert "cell = " + ", ".join(f"wseed {s}" for s in seeds) in out
    assert "more per load for the merge" in out
    requests = job_requests(spawner.children[0])
    assert [r["merge"]["random_seed"] for r in requests] == list(seeds)
    assert {(r["merge"]["low"], r["merge"]["high"]) for r in requests} == {(0.0, 1.0)}
    assert {r["merge"]["method"] for r in requests} == {"weighted_sum"}
    assert {r["merge"]["weights"] for r in requests} == {None}
    assert {r["seed"] for r in requests} == {42} and {r["prompt"] for r in requests} == {
        "a red cat"
    }
    child = spawner.children[0]
    assert isinstance(child, GridChild)
    sheet = child.job["sheets"]["sheets"][0]
    assert sheet["columns"] == [f"wseed {s}" for s in seeds]


def test_the_merge_of_the_base_is_not_shown_as_the_merge_of_the_run(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    code, out, _ = run(capsys, *base(home, "--out", str(home / "r"), "--check"))

    assert code == 0
    assert "Weights: global=1" not in out and "To keep it, run this" not in out
    assert "8 temporary merges (weighted_sum)" in out
    assert "random weights for every block between 0 and 1" in out
    assert "A: a.safetensors" in out and "B: b.safetensors" in out


def test_each_cell_has_the_command_that_saves_its_merge_in_the_terminal_and_in_a_file(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    folder = home / "run"

    code, out, _ = run(
        capsys,
        *base(home, "--out", str(folder), "--explore-seed", str(SEED), "--count", "3",
              "--method", "slerp", "--low", "0.2", "--high", "0.7", "--no-hash"),
    )  # fmt: skip

    assert code == 0
    seeds = weight_seeds(SEED, 3)
    lines = [
        line
        for seed, number in zip(seeds, (1, 2, 3), strict=True)
        for line in (
            f"# cell_0{number}.png (wseed {seed})",
            f"anima-merger merge {(home / 'a.safetensors').resolve()} "
            f"{(home / 'b.safetensors').resolve()} --method slerp "
            f"--precision {MERGE_PRECISION.value} --random-seed {seed} --low 0.2 --high 0.7 "
            f"--out {folder.resolve() / f'explore_wseed_{seed}.safetensors'}",
        )
    ]
    assert out.splitlines()[-len(lines) - 1 : -1] == lines
    text = (folder / EXPLORE_FILE).read_text(encoding="utf-8")
    assert text == "\n".join([EXPLORE_MARK, *lines]) + "\n"
    assert f"The same lines are in {folder / EXPLORE_FILE}" in out


def test_a_path_with_a_space_is_quoted_in_the_command(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    code, out, _ = run(
        capsys,
        *base(home, "--out", str(home / "r"), "--count", "1", "--no-hash", names=("a b", "c")),
    )

    assert code == 0 and f"merge '{home / 'a b.safetensors'}' {home / 'c.safetensors'} " in out


def test_without_an_explore_seed_a_fresh_one_is_printed_to_repeat_the_run(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    monkeypatch.setattr("anima_merger.cli_explore_parser.fresh_explore_seed", lambda: 4321)

    code, out, _ = run(capsys, *base(home, "--count", "2", "--out", str(home / "r"), "--check"))

    assert code == 0 and "Explore seed: 4321" in out and "--explore-seed 4321" in out
    assert f"wseed {weight_seeds(4321, 2)[0]}" in out


def test_a_default_folder_is_named_explore_and_the_merge(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    code, out, _ = run(capsys, *base(home, "--count", "1", "--no-hash"))

    assert code == 0 and "explore_merge_a_" in out


def test_the_lora_and_the_image_options_are_the_same_in_every_cell(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    code, _, _ = run(
        capsys,
        *base(home, "--out", str(home / "r"), "--count", "3", "--no-hash", "--seed", "9",
              "--steps", "12", "--lora", str(lora(home)), "--strength", "0.6"),
    )  # fmt: skip

    requests = job_requests(spawner.children[0])
    assert code == 0 and len(requests) == 3
    assert {(r["seed"], r["steps"]) for r in requests} == {(9, 12)}
    assert [[(Path(x["path"]).name, x["strength"]) for x in r["loras"]] for r in requests] == [
        [("style.safetensors", 0.6)]
    ] * 3


def test_check_shows_the_plan_and_starts_nothing(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "r"

    code, out, _ = run(capsys, *base(home, "--out", str(folder), "--check"))

    assert code == 0 and "Nothing was hashed, written or started (--check)" in out
    assert spawner.launches == [] and not folder.exists()
    assert "Merges to keep" not in out


def test_a_stopped_run_is_resumed_with_the_same_explore_seed(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = home / "r"
    args = base(
        home, "--out", str(folder), "--explore-seed", str(SEED), "--count", "4", "--no-hash"
    )
    use_grid(monkeypatch, lambda launch: GridChild(launch, fail_after=2))
    code, _, err = run(capsys, *args)
    assert code == 1 and "2 of 4 cells are written" in err
    assert "run the same command again with --explore-seed 77 and --count 4" in err
    assert not (folder / EXPLORE_FILE).exists()
    spawner = use_grid(monkeypatch)

    code, out, _ = run(capsys, *args)

    assert code == 0 and "Model loads: 2" in out
    assert [r["merge"]["random_seed"] for r in job_requests(spawner.children[0])] == list(
        weight_seeds(SEED, 4)[2:]
    )
    assert (folder / EXPLORE_FILE).exists()


def test_a_stopped_run_without_out_is_resumed_with_the_folder_and_the_seed(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch, lambda launch: GridChild(launch, fail_after=1))

    code, _, err = run(
        capsys, *base(home, "--explore-seed", str(SEED), "--count", "3", "--no-hash")
    )

    assert code == 1 and "with --out " in err and "and --explore-seed 77 and --count 3" in err


@pytest.mark.parametrize(
    "change",
    [
        ["--explore-seed", "78"],
        ["--high", "0.8"],
        ["--low", "0.1"],
        ["--method", "slerp"],
        ["--count", "3"],
        ["--prompt", "a dog"],
    ],
)
def test_another_run_is_refused_by_a_folder_that_holds_this_one(
    home: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    change: list[str],
) -> None:
    use_grid(monkeypatch)
    folder = str(home / "r")
    first = base(home, "--out", folder, "--explore-seed", str(SEED), "--count", "2", "--no-hash")
    assert run(capsys, *first)[0] == 0

    code, _, err = run(capsys, *first, *change)

    assert code == 1 and "different grid" in err


def test_a_finished_folder_builds_the_sheet_and_the_commands_again_without_a_model(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "r"
    args = base(
        home, "--out", str(folder), "--explore-seed", str(SEED), "--count", "2", "--no-hash"
    )
    _, first, _ = run(capsys, *args)
    (folder / EXPLORE_FILE).unlink()
    (folder / "sheet.jpg").unlink()

    code, out, _ = run(capsys, *args)

    assert code == 0 and "Every cell of the grid is already written" in out
    assert len(spawner.launches) == 2 and "--sheet_job" in spawner.launches[1].arguments
    assert (folder / EXPLORE_FILE).exists() and (folder / "sheet.jpg").exists()
    assert out.splitlines()[-4:] == first.splitlines()[-4:]  # the commands are the same


def test_a_file_of_the_user_named_explore_txt_is_kept_and_the_commands_are_still_shown(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    folder = home / "r"
    args = base(
        home, "--out", str(folder), "--explore-seed", str(SEED), "--count", "2", "--no-hash"
    )
    run(capsys, *args)
    (folder / EXPLORE_FILE).unlink()
    (folder / EXPLORE_FILE).write_text("my notes")

    code, out, _ = run(capsys, *args)

    assert code == 0 and (folder / EXPLORE_FILE).read_text() == "my notes"
    assert "anima-merger merge" in out and "explore.txt was not written" in out
    assert "did not make it" in out


def test_a_merge_that_fails_its_checks_is_one_problem_and_nothing_starts(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    real = __import__("anima_merger.cli_grid_plan", fromlist=["x"]).prepare_merge_use

    def fake(use: object) -> object:
        setup = real(use)
        return type("S", (), {"problems": ("merge says no",), "warnings": (), "use": setup.use})()

    monkeypatch.setattr("anima_merger.cli_grid_plan.prepare_merge_use", fake)

    code, _, err = run(capsys, *base(home, "--out", str(home / "r"), "--count", "2"))

    assert code == 1 and err.count("merge says no") == 1 and spawner.launches == []
    assert "was not made" in err


def test_incompatible_checkpoints_are_said_once(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    small = checkpoint(home, "small.safetensors", 28)
    big = checkpoint(home, "big.safetensors", 40)

    code, _, err = run(
        capsys,
        "--merge",
        str(small),
        str(big),
        "--prompt",
        "p",
        "--out",
        str(home / "r"),
        "--count",
        "2",
    )

    assert code == 1 and spawner.launches == []
    problems = [line for line in err.splitlines() if line.strip()]
    assert len(problems) == len(set(problems))


def test_the_grid_file_keeps_the_explore_seed_and_the_bounds(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    folder = home / "r"

    run(
        capsys,
        *base(home, "--out", str(folder), "--explore-seed", str(SEED), "--count", "2",
              "--low", "0.1", "--no-hash"),
    )  # fmt: skip

    definition = json.loads((folder / GRID_FILE).read_text())["definition"]
    assert definition["explore"] == {"seed": SEED}
    assert (definition["base"]["merge"]["low"], definition["base"]["merge"]["high"]) == (0.1, 1.0)
    assert definition["axes"][0]["values"] == [f"wseed {s}" for s in weight_seeds(SEED, 2)]


def test_ctrl_c_stops_the_run_with_130_and_no_commands(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch, lambda launch: GridChild(launch, interrupt_after=1))
    folder = home / "r"

    code, out, err = run(capsys, *base(home, "--out", str(folder), "--count", "3", "--no-hash"))

    assert code == 130 and "Grid cancelled" in err and "--explore-seed" in err
    assert "Merges to keep" not in out and not (folder / EXPLORE_FILE).exists()
