"""`grid` with the scale axis: a run with a fake child process, from the command line to the
folder of cells."""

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
    code = main(["grid", *argv])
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


def child_of(spawner: object) -> GridChild:
    child = spawner.children[0]  # type: ignore[attr-defined]
    assert isinstance(child, GridChild)
    return child


def scales(child: GridChild, lora_index: int = 0) -> list[Any]:
    return [c["request"]["loras"][lora_index].get("block_scale") for c in child.job["cells"]]


def test_a_scale_axis_makes_one_cell_for_each_value_with_the_blocks_scaled(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    folder = home / "run"
    argv = base(home, "--x", "scale=0,0.5,1", "--scale-blocks", "12-15", "--out", str(folder))

    code, out, err = run(capsys, *argv)

    assert (code, err) == (0, "")
    assert "Grid: 3 cells (3)" in out and "Model loads: 3" in out
    assert "x: scale = blocks 12-15 x0, blocks 12-15 x0.5, blocks 12-15 x1" in out
    child = child_of(spawner)
    assert scales(child) == [
        {"blocks": [12, 13, 14, 15], "value": 0.0},
        {"blocks": [12, 13, 14, 15], "value": 0.5},
        None,
    ]
    sheet = child.job["sheets"]["sheets"][0]
    assert sheet["columns"] == ["blocks 12-15 x0", "blocks 12-15 x0.5", "blocks 12-15 x1"]


def test_it_combines_with_a_strength_axis_and_each_scale_is_its_own_load(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    argv = base(home, "--x", "scale=0,0.5,1", "--y", "strength1=0.8,1", "--seed", "7",
                "--scale-blocks", "12-15", "--out", str(home / "r"))  # fmt: skip

    code, out, _ = run(capsys, *argv)

    assert code == 0 and "Grid: 6 cells (3 x 2)" in out and "Model loads: 6" in out
    child = child_of(spawner)
    sheet = child.job["sheets"]["sheets"][0]
    assert sheet["rows"] == ["strength1 = 0.8", "strength1 = 1"]
    requests = [c["request"] for c in child.job["cells"]]
    assert [r["loras"][0]["strength"] for r in requests] == [0.8, 0.8, 0.8, 1.0, 1.0, 1.0]


def test_a_selection_of_several_items_is_one_selection_and_the_second_lora_can_be_scaled(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    other = lora(home, "other.safetensors")
    argv = base(home, "--lora", str(other), "--strength", "0.3", "--x", "scale=0.5",
                "--scale-blocks", "8-11,16-17,3", "--scale-lora", "2",
                "--out", str(home / "r"))  # fmt: skip

    code, out, _ = run(capsys, *argv)

    assert code == 0
    child = child_of(spawner)
    assert scales(child, 0) == [None]
    assert scales(child, 1) == [{"blocks": [3, 8, 9, 10, 11, 16, 17], "value": 0.5}]
    assert "blocks 3,8-11,16-17 x0.5" in out


def test_the_label_names_only_the_blocks_the_lora_has_weights_in(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    partial = partial_lora(home, (10, 11, 12))
    argv = base(home, "--x", "scale=0", "--scale-blocks", "8-13", "--out", str(home / "r"),
                lora_file=partial)  # fmt: skip

    code, out, _ = run(capsys, *argv)

    assert code == 0 and "blocks 10-12 x0" in out
    assert scales(child_of(spawner)) == [{"blocks": [10, 11, 12], "value": 0.0}]


def test_each_image_says_its_block_scale_in_its_own_metadata(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    run(capsys, *base(home, "--x", "scale=0.5,1", "--scale-blocks", "0-2,5", "--no-hash",
                      "--out", str(home / "r")))  # fmt: skip

    cells = child_of(spawner).job["cells"]
    settings = [json.loads(c["png_settings"])["request"]["loras"][0] for c in cells]
    assert settings[0]["block_scale"] == {"blocks": [0, 1, 2, 5], "value": 0.5}
    assert "block_scale" not in settings[1]
    assert "LoRA block scale: style blocks 0-2,5 x0.5" in cells[0]["png_parameters"]
    assert "LoRA block scale" not in cells[1]["png_parameters"]


def test_it_works_with_a_merge_and_its_axes(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    a = checkpoint(home, "a.safetensors")
    b = checkpoint(home, "b.safetensors")
    argv = ["--merge", str(a), str(b), "--prompt", "a cat", "--lora", str(lora(home)),
            "--x", "scale=0,0.5", "--y", "weight=0.3,0.6", "--scale-blocks", "12-15",
            "--out", str(home / "r"), "--no-hash"]  # fmt: skip

    code, out, err = run(capsys, *argv)

    assert code == 0, err + out
    requests = [c["request"] for c in child_of(spawner).job["cells"]]
    assert [r["merge"]["weights"] for r in requests] == ["global=0.3"] * 2 + ["global=0.6"] * 2
    assert [r["loras"][0]["block_scale"]["value"] for r in requests] == [0.0, 0.5, 0.0, 0.5]


def test_check_shows_the_plan_and_starts_nothing(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    code, out, _ = run(capsys, *base(home, "--x", "scale=0,0.5", "--scale-blocks", "3", "--check"))

    assert code == 0 and "blocks" in out and spawner.launches == []


def test_the_same_command_resumes_and_other_blocks_or_values_are_another_grid(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    args = base(home, "--x", "scale=0,0.5", "--scale-blocks", "12-15", "--no-hash",
                "--out", str(home / "r"))  # fmt: skip
    run(capsys, *args)
    (home / "r" / "sheet.jpg").unlink()

    code, out, _ = run(capsys, *args)
    assert code == 0 and "Every cell of the grid is already written" in out
    description = json.loads((home / "r" / GRID_FILE).read_text())
    assert description["definition"]["axes"][0]["values"] == [
        "blocks 12-15 x0", "blocks 12-15 x0.5"
    ]  # fmt: skip

    code, _, err = run(capsys, *base(home, "--x", "scale=0,0.5", "--scale-blocks", "12-16",
                                     "--no-hash", "--out", str(home / "r")))  # fmt: skip
    assert code == 1 and "different grid" in err
    code, _, err = run(capsys, *base(home, "--x", "scale=0,0.25", "--scale-blocks", "12-15",
                                     "--no-hash", "--out", str(home / "r")))  # fmt: skip
    assert code == 1 and "different grid" in err


def test_blocks_the_lora_has_no_weights_in_stop_the_run_with_the_reason(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    partial = partial_lora(home, (0, 1))

    code, out, err = run(
        capsys,
        *base(home, "--x", "scale=0", "--scale-blocks", "20-22", "--out", str(home / "r"),
              lora_file=partial),
    )  # fmt: skip

    assert code == 1 and spawner.launches == []
    assert "--scale-blocks 20-22" in out + err and "no weights" in out + err


def test_blocks_past_the_end_of_the_model_stop_the_run(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    code, out, err = run(
        capsys, *base(home, "--x", "scale=0", "--scale-blocks", "27-30", "--out", str(home / "r"))
    )

    assert code == 1 and spawner.launches == []
    assert "28 blocks" in out + err and "--scale-blocks" in out + err


def test_a_strength_of_zero_on_the_scaled_lora_is_a_problem(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    code, out, err = run(
        capsys,
        *base(home, "--x", "scale=0.5", "--y", "strength1=0,1", "--scale-blocks", "3",
              "--out", str(home / "r")),
    )  # fmt: skip

    assert code == 1 and spawner.launches == []
    assert "strength 0" in out + err and "LoRA 1" in out + err


def test_the_scaled_lora_given_twice_is_a_problem(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    style = lora(home)
    argv = base(home, "--lora", str(style), "--strength", "0.2", "--x", "scale=0.5",
                "--scale-blocks", "3", "--out", str(home / "r"), lora_file=style)  # fmt: skip

    code, out, err = run(capsys, *argv)

    assert code == 1 and spawner.launches == []
    assert "LoRA 1" in out + err and "LoRA 2" in out + err and "once" in out + err


def test_a_queue_line_can_have_the_scale_axis(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    line = " ".join(
        f"'{part}'"
        for part in base(
            home,
            "--x",
            "scale=0,0.5",
            "--scale-blocks",
            "12-15",
            "--no-hash",
            "--out",
            str(home / "q"),
        )  # fmt: skip
    )
    queue = home / "queue.txt"
    queue.write_text(line + "\n")

    code = main(["grid", "--queue", str(queue)])

    assert code == 0, capsys.readouterr()
    assert scales(child_of(spawner))[0] == {"blocks": [12, 13, 14, 15], "value": 0.0}


def test_a_lora_made_for_another_generation_is_said_once_with_the_other_problems(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    wrong = lora(home, "wrong.safetensors", blocks=40)

    code, out, err = run(
        capsys,
        *base(home, "--x", "scale=0", "--scale-blocks", "3", "--out", str(home / "r"),
              lora_file=wrong),
    )  # fmt: skip

    assert code == 1 and spawner.launches == []
    assert "40 blocks" in out + err and "--scale-blocks" not in err.replace("--scale-blocks 3:", "")


def test_with_several_loras_the_label_and_the_resume_say_which_lora_is_scaled(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)
    other = lora(home, "other.safetensors")

    def argv(number: str) -> list[str]:
        return base(home, "--lora", str(other), "--strength", "0.3", "--x", "scale=0.5",
                    "--scale-blocks", "12-15", "--scale-lora", number, "--no-hash",
                    "--out", str(home / "r"))  # fmt: skip

    second = argv("2")  # the files are written once: a resume needs the same files
    code, out, _ = run(capsys, *second)
    assert code == 0 and "LoRA 2 blocks 12-15 x0.5" in out
    definition = json.loads((home / "r" / GRID_FILE).read_text())["definition"]
    assert definition["scale_lora"] == {"number": 2, "file": "other.safetensors"}
    (home / "r" / "sheet.jpg").unlink()
    again = run(capsys, *second)
    assert again[0] == 0, again

    first = list(second)
    first[first.index("--scale-lora") + 1] = "1"
    code, _, err = run(capsys, *first)
    assert code == 1 and "different grid" in err


def test_with_one_lora_the_label_has_no_number_and_a_grid_without_a_scale_has_no_entry(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    run(capsys, *base(home, "--x", "scale=0.5", "--scale-blocks", "3", "--out", str(home / "a")))
    run(capsys, *base(home, "--x", "seed=1,2", "--out", str(home / "b")))

    first = json.loads((home / "a" / GRID_FILE).read_text())["definition"]
    assert first["axes"][0]["values"] == ["block 3 x0.5"]
    assert first["scale_lora"] == {"number": 1, "file": "style.safetensors"}
    assert "scale_lora" not in json.loads((home / "b" / GRID_FILE).read_text())["definition"]
