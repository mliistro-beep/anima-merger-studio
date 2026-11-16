"""`blocks`: a run with a fake child process, from the command line to the folder of cells."""

import json
from pathlib import Path
from typing import Any

import pytest
from safetensors import safe_open
from safetensors.torch import save_file

from anima_merger.cli import main
from anima_merger.preview.grid_folder import GRID_FILE
from tests.unit.generate_helpers import checkpoint, link_models, lora, make_home
from tests.unit.grid_helpers import GridChild, use_grid


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = make_home(tmp_path, monkeypatch)
    link_models(home)
    return home


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["blocks", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def base(home: Path, *more: str, blocks: int = 28, lora_file: Path | None = None) -> list[str]:
    style = lora_file or lora(home, blocks=blocks)
    return [
        "--model", str(checkpoint(home, "anima.safetensors", blocks)), "--prompt", "a red cat",
        "--lora", str(style), "--strength", "0.8", *more,
    ]  # fmt: skip


def partial_lora(home: Path, keep: tuple[int, ...]) -> Path:
    full = lora(home, "full.safetensors")
    with safe_open(str(full), "pt") as handle:
        tensors = {
            key: handle.get_tensor(key)
            for key in handle.keys()  # noqa: SIM118
            if any(f"_blocks_{n}_" in key for n in keep)
        }
        metadata = handle.metadata()
    path = home / "partial.safetensors"
    save_file(tensors, str(path), metadata=metadata)
    return path


def job_requests(child: object) -> list[Any]:
    assert isinstance(child, GridChild)
    return [cell["request"] for cell in child.job["cells"]]


def test_the_cells_are_the_reference_four_groups_and_the_lora_off(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "run"

    code, out, err = run(capsys, *base(home, "--out", str(folder)))

    assert (code, err) == (0, "")
    assert sorted(p.name for p in folder.iterdir()) == [
        "blocks.csv", *(f"cell_0{n}.png" for n in range(1, 7)),
        *(f"diff_0{n}.png" for n in range(2, 7)), GRID_FILE, "sheet.jpg",
    ]  # fmt: skip
    assert "Grid: 6 cells (6)" in out and "Model loads: 6" in out
    assert "cell = ref, blocks 0-6 @0, blocks 7-13 @0, blocks 14-20 @0" in out
    assert "blocks 21-27 @0, off" in out
    assert "LoRA 1" in out and "28 blocks" in out
    child = spawner.children[0]
    requests = job_requests(child)
    scales = [r["loras"][0].get("block_scale") for r in requests[:-1]]
    assert scales[0] is None
    assert [s["blocks"][0] for s in scales[1:]] == [0, 7, 14, 21]
    assert all(s["value"] == 0.0 for s in scales[1:])
    assert requests[-1]["loras"] == []
    assert {r["seed"] for r in requests} == {42} and {r["prompt"] for r in requests} == {
        "a red cat"
    }
    assert isinstance(child, GridChild)
    sheet = child.job["sheets"]["sheets"][0]
    assert sheet["columns"][0] == "ref" and sheet["columns"][-1] == "off"
    assert sheet["columns"][1] == "blocks 0-6 @0"


def test_each_image_says_its_block_scale_in_its_own_metadata(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    run(
        capsys,
        *base(home, "--out", str(home / "r"), "--groups", "2", "--value", "0.5", "--no-hash"),
    )

    child = spawner.children[0]
    assert isinstance(child, GridChild)
    settings = [json.loads(c["png_settings"])["request"]["loras"] for c in child.job["cells"]]
    assert settings[1][0]["block_scale"] == {"blocks": list(range(14)), "value": 0.5}
    assert "block_scale" not in settings[0][0] and settings[3] == []
    assert "LoRA block scale: style blocks 0-13 x0.5" in child.job["cells"][1]["png_parameters"]


def test_a_list_of_blocks_makes_one_cell_for_each_item(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    code, out, _ = run(
        capsys, *base(home, "--out", str(home / "r"), "--blocks", "0-10,18-27,5", "--value", "-0.5")
    )

    assert (
        code == 0 and "cell = ref, blocks 0-10 @-0.5, blocks 18-27 @-0.5, block 5 @-0.5, off" in out
    )
    requests = job_requests(spawner.children[0])
    assert requests[3]["loras"][0]["block_scale"] == {"blocks": [5], "value": -0.5}


def test_other_loras_stay_in_every_cell_but_the_analysed_one_goes_off(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    fixed = lora(home, "fixed.safetensors")

    code, _, _ = run(
        capsys,
        *base(
            home,
            "--out",
            str(home / "r"),
            "--groups",
            "2",
            "--lora",
            str(fixed),
            "--strength",
            "0.3",
        ),  # fmt: skip
    )

    names = [
        [Path(item["path"]).name for item in r["loras"]] for r in job_requests(spawner.children[0])
    ]
    assert code == 0 and names == [["style.safetensors", "fixed.safetensors"]] * 3 + [
        ["fixed.safetensors"]
    ]


def test_a_default_folder_is_named_blocks_and_the_model(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    code, out, _ = run(capsys, *base(home, "--groups", "1", "--no-hash"))

    assert code == 0 and "blocks_anima_" in out


def test_check_shows_the_plan_and_starts_nothing(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "r"

    code, out, _ = run(capsys, *base(home, "--out", str(folder), "--check"))

    assert code == 0 and "Nothing was hashed, written or started (--check)" in out
    assert spawner.launches == [] and not folder.exists()


def test_a_second_run_on_the_same_folder_only_builds_the_sheet(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    args = base(home, "--out", str(home / "r"), "--groups", "2", "--no-hash")
    run(capsys, *args)
    (home / "r" / "sheet.jpg").unlink()

    code, out, _ = run(capsys, *args)

    assert code == 0 and "Every cell of the grid is already written" in out
    assert len(spawner.launches) == 2


def test_another_value_is_another_run_and_the_folder_refuses_it(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    args = base(home, "--out", str(home / "r"), "--groups", "2", "--no-hash")
    run(capsys, *args)

    code, _, err = run(capsys, *args, "--value", "0.5")

    assert code == 1 and "different grid" in err


def test_more_groups_than_blocks_with_weights_is_a_usage_error_naming_the_most(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    few = partial_lora(home, (3, 4, 9))

    code, out, err = run(capsys, *base(home, "--groups", "4", lora_file=few))

    assert code == 2 and "3 blocks" in err and "at most 3" in err and spawner.launches == []


def test_groups_follow_the_blocks_the_lora_has_weights_in(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    few = partial_lora(home, (3, 4, 9))

    model = str(checkpoint(home))

    code, out, _ = run(
        capsys, "--model", model, "--prompt", "p", "--lora", str(few), "--groups", "2", "--check"
    )

    assert code == 0 and "cell = ref, blocks 3-4 @0, block 9 @0, off" in out


def test_blocks_the_lora_has_no_weights_in_are_listed_as_problems_and_nothing_starts(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    few = partial_lora(home, (3, 4))

    code, out, err = run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p", "--lora", str(few),
        "--blocks", "3,10-12,30", "--out", str(home / "r"),
    )  # fmt: skip

    assert code == 1 and spawner.launches == [] and not (home / "r").exists()
    assert "--blocks 10-12: the LoRA has no weights" in err and "(it has them in 3-4)" in err
    assert "--blocks 30" in err and "28 blocks" in err and "was not made" in err


def test_a_lora_of_another_generation_is_a_problem_with_the_remap_advice(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    older = lora(home, "older.safetensors", blocks=28)

    code, _, err = run(
        capsys, "--model", str(checkpoint(home, "big.safetensors", 40)), "--prompt", "p",
        "--lora", str(older), "--out", str(home / "r"),
    )  # fmt: skip

    assert code == 1 and "remap" in err and spawner.launches == []


def test_ctrl_c_stops_the_run_with_130(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch, lambda launch: GridChild(launch, interrupt_after=1))

    code, _, err = run(capsys, *base(home, "--out", str(home / "r"), "--groups", "2", "--no-hash"))

    assert code == 130 and "Grid cancelled: 1 of 4 cells are written" in err


def test_another_list_of_blocks_is_another_run_and_the_folder_refuses_it(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    folder = str(home / "r")
    run(capsys, *base(home, "--out", folder, "--blocks", "0-5,9", "--no-hash"))

    code, _, err = run(capsys, *base(home, "--out", folder, "--blocks", "0-5,10", "--no-hash"))

    assert code == 1 and "different grid" in err


def test_a_lora_that_changed_stops_the_resume_of_the_folder(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    args = base(home, "--out", str(home / "r"), "--groups", "2", "--no-hash")
    run(capsys, *args)
    style = home / "style.safetensors"
    style.write_bytes(style.read_bytes() + b" ")  # the same name, another size

    code, _, err = run(capsys, *args)

    assert code == 1 and "style.safetensors" in err


def test_the_value_of_the_cells_is_written_in_full(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    code, out, _ = run(capsys, *base(home, "--groups", "1", "--value", "0.1234567", "--check"))

    assert code == 0 and "blocks 0-27 @0.1234567" in out


def test_the_analysed_lora_given_again_is_a_problem_before_anything_starts(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    style = home / "style.safetensors"
    base_args = base(home, "--out", str(home / "r"), "--lora", str(style), "--strength", "0.3")

    code, _, err = run(capsys, *base_args)

    assert code == 1 and spawner.launches == [] and not (home / "r").exists()
    assert "LoRA 1" in err and "LoRA 2" in err and "style.safetensors" in err
    assert "once" in err and "strengths" in err


def test_the_analysed_lora_at_strength_zero_is_a_usage_error(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    args = base(home)
    args[args.index("--strength") + 1] = "0"

    code, _, err = run(capsys, *args)

    assert code == 2 and "--strength 0" in err and "reference" in err and spawner.launches == []


def test_the_list_of_blocks_too_long_is_a_usage_error_before_it_is_read(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    code, _, err = run(capsys, *base(home, "--blocks", ",".join(["0"] * 500)))

    assert code == 2 and "limit is 100" in err


def test_the_job_tells_the_script_which_cells_to_score(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    run(capsys, *base(home, "--out", str(home / "r"), "--groups", "2", "--no-hash"))

    child = spawner.children[0]
    assert isinstance(child, GridChild)
    cells = child.job["sheets"]["blocks"]["cells"]
    assert [(c["file"], c["role"], c["label"], c["blocks"], c["value"]) for c in cells] == [
        ("cell_01.png", "ref", "ref", "", ""),
        ("cell_02.png", "group", "blocks 0-13 @0", "0-13", "0"),
        ("cell_03.png", "group", "blocks 14-27 @0", "14-27", "0"),
        ("cell_04.png", "off", "off", "", ""),
    ]


def test_the_run_ends_with_the_files_and_the_ranking_of_the_groups(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    folder = home / "r"

    code, out, err = run(capsys, *base(home, "--out", str(folder), "--groups", "3", "--no-hash"))

    assert (code, err) == (0, "")
    lines = out.splitlines()
    start = lines.index(f"Grid written: {folder} (5 cells)")
    assert lines[start + 1] == f"Sheet written: {folder / 'sheet.jpg'}"
    assert lines[start + 2].startswith(f"Difference images written: 4 in {folder}")
    assert lines[start + 3] == f"Scores written: {folder / 'blocks.csv'}"
    ranking = [line for line in lines[start:] if line.startswith("  ")]
    assert [line.split()[1:3] for line in ranking] == [
        ["blocks", "19-27"], ["blocks", "10-18"], ["blocks", "0-9"],
    ]  # fmt: skip
    assert "share  30%" in ranking[0] and "(probabile" in lines[start + 4]


def test_a_second_run_scores_the_cells_again_without_loading_a_model(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "r"
    args = base(home, "--out", str(folder), "--groups", "2", "--no-hash")
    run(capsys, *args)
    for name in ("sheet.jpg", "blocks.csv", "diff_02.png"):
        (folder / name).unlink()

    code, out, _ = run(capsys, *args)

    assert code == 0 and "Every cell of the grid is already written" in out
    assert [p.name for p in folder.iterdir() if p.name.startswith(("diff_", "blocks"))] != []
    assert (folder / "blocks.csv").exists() and (folder / "diff_02.png").exists()
    assert "Difference images written: 3 in" in out and "share" in out
    assert len(spawner.launches) == 2 and "--sheet_job" in spawner.launches[1].arguments


def test_a_script_that_reports_no_scores_leaves_a_note_instead_of_a_ranking(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    from tests.unit import grid_helpers

    monkeypatch.setattr(
        grid_helpers,
        "write_blocks",
        lambda sheets: iter(["CSV: " + str(Path(sheets["folder"]) / "blocks.csv")]),
    )

    code, out, _ = run(capsys, *base(home, "--out", str(home / "r"), "--groups", "2", "--no-hash"))

    assert code == 0 and "were not reported" in out


def test_grid_itself_prints_nothing_of_blocks(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    code = main(
        ["grid", "--model", str(checkpoint(home, "anima.safetensors")), "--prompt", "a cat",
         "--out", str(home / "g"), "--x", "seed=1,2", "--no-hash"]
    )  # fmt: skip

    out = capsys.readouterr().out
    assert code == 0 and "Difference" not in out and "Scores" not in out
    assert not (home / "g" / "blocks.csv").exists()
