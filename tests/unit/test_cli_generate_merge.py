"""`generate --merge`: the checks before the start, the plan, the file that carries the merge to
the script and what is printed (a fake child process takes the place of the script)."""

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.cli_generate_plan import Hooks
from anima_merger.preview.command import Launch
from anima_merger.preview.merge_job import read_job_file
from anima_merger.preview.run_process import ChildStartError, spawn_process
from anima_merger.preview.vram_profile import MERGE_RAM_MIB
from tests.unit.generate_helpers import (
    NOW,
    FakeChild,
    checkpoint,
    data_dir,
    link_models,
    lora,
    make_home,
    output_of,
    success_child,
    use_spawner,
)
from tests.unit.test_cli_generate import argument_after, png_settings
from tests.unit.test_preview_run_process import SCRIPT

SWAP_GPU_MIB = 4000  # too little for the standard profile


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = make_home(tmp_path, monkeypatch)
    link_models(home)
    return home


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["generate", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def sources(home: Path, blocks: int = 28, other: int | None = None) -> tuple[Path, Path]:
    first = checkpoint(home, "a.safetensors", blocks)
    second = checkpoint(home, "b.safetensors", blocks if other is None else other)
    return first, second


def merge_args(first: Path, second: Path, *more: str) -> list[str]:
    return [
        "--merge",
        str(first),
        str(second),
        "--prompt",
        "a cat",
        "--weights",
        "global=0.5",
        *more,
    ]


def job_files(home: Path) -> list[Path]:
    work = data_dir(home) / "work"
    return sorted(work.glob("merge-*.json")) if work.exists() else []


def set_ram(monkeypatch: pytest.MonkeyPatch, ram: int | None, gpu: int = 11000) -> None:
    monkeypatch.setattr(
        "anima_merger.cli_generate._HOOKS", Hooks(lambda: NOW, lambda index: gpu, lambda: ram)
    )


def test_a_run_gives_the_script_the_merge_in_a_private_file_and_removes_it(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home, 40)
    seen: dict[str, object] = {}

    def child(launch: Launch) -> FakeChild:
        path = Path(argument_after(launch, "--merge_job"))
        seen["job"] = read_job_file(path)
        seen["mode"] = stat.S_IMODE(os.stat(path).st_mode)
        seen["folder"] = path.parent
        return success_child(launch)

    spawner = use_spawner(monkeypatch, child)

    code, out, err = run(capsys, *merge_args(first, second, "--method", "slerp", "--seed", "7"))

    job = seen["job"]
    assert (code, err) == (0, "")
    assert (job.sources, job.method, job.weights, job.blocks) == (  # type: ignore[attr-defined]
        (first, second),
        "slerp",
        "global=0.5",
        40,
    )
    assert seen["mode"] == 0o600 and seen["folder"] == data_dir(home) / "work"
    assert job_files(home) == []
    launch = spawner.launches[0]
    assert argument_after(launch, "--dit") == str(first)
    assert argument_after(launch, "--blocks") == "40"
    assert "Merge (temporary, the merged model is not saved): slerp" in out
    assert "  A: a.safetensors (anima-2.9b, 40 blocks)" in out
    assert "  B: b.safetensors" in out
    assert "  Weights: global=0.5" in out
    assert "Image written:" in out
    assert (data_dir(home) / "generated" / "merge_a_s7_20261115-103005.png").exists()


def test_the_ready_merge_line_is_shown_before_and_after_the_image(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    use_spawner(monkeypatch)

    _, out, _ = run(capsys, *merge_args(first, second))

    ready = (
        f"anima-merger merge {first} {second} --method weighted_sum --precision bf16 "
        "--weights=global=0.5 --out MERGED.safetensors"
    )
    lines = out.splitlines()
    written = next(n for n, line in enumerate(lines) if line.startswith("Image written:"))
    assert any(ready in line for line in lines[:written])
    assert any("not saved" in line for line in lines[written:])
    assert ready in lines[-1]


def test_the_metadata_has_the_merge_and_the_hashes_of_the_sources(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    spawner = use_spawner(monkeypatch)

    run(capsys, *merge_args(first, second, "--new-blocks", "from_source"))

    launch = spawner.launches[0]
    parameters = next(a for a in launch.arguments if a.startswith("--png_parameters="))
    entry = png_settings(launch)["request"]["merge"]  # type: ignore[index]
    assert "Model: temporary merge of a + b," in parameters
    assert [s["file"] for s in entry["sources"]] == ["a.safetensors", "b.safetensors"]
    assert all(len(s["sha256"]) == 64 for s in entry["sources"])
    assert (entry["method"], entry["weights"], entry["new_blocks"]) == (
        "weighted_sum",
        "global=0.5",
        "from_source",
    )
    assert str(home) not in " ".join(a for a in launch.arguments if a.startswith("--png_"))


def test_no_hash_leaves_the_hashes_of_the_sources_out(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    spawner = use_spawner(monkeypatch)

    run(capsys, *merge_args(first, second, "--no-hash"))

    settings = png_settings(spawner.launches[0])
    assert "sha256" not in settings
    assert settings["request"]["merge"]["sources"][0] == {"file": "a.safetensors"}  # type: ignore[index]


def test_check_shows_the_merge_and_its_memory_and_creates_nothing(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home, 40)
    spawner = use_spawner(monkeypatch)

    code, out, err = run(capsys, *merge_args(first, second, "--check"))

    assert (code, err) == (0, "")
    assert spawner.launches == [] and job_files(home) == []
    assert not (data_dir(home) / "work").exists()
    assert "Merge (temporary, the merged model is not saved): weighted_sum" in out
    # the standard profile: the merge adds nothing to the peak (the text encoder)
    assert "4150 MiB of RAM (probabile)" in out and "for the merge" not in out
    assert "An image could be made" in out


def test_check_says_what_the_merge_adds_to_a_profile_that_keeps_blocks_in_ram(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home, 40)
    set_ram(monkeypatch, 16000, gpu=SWAP_GPU_MIB)

    code, out, _ = run(capsys, *merge_args(first, second, "--check"))

    cost = round(MERGE_RAM_MIB * 40 / 28)
    ram = 7250 + round(4050 * 40 / 28) - 4050 + cost
    assert code == 0
    assert f"{ram} MiB of RAM (probabile), of which about {cost} MiB for the merge" in out


def test_an_automatic_method_with_three_sources_and_a_preset_is_understood(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    third = checkpoint(home, "c.safetensors")
    use_spawner(monkeypatch)

    code, out, _ = run(
        capsys, "--merge", str(first), str(second), str(third), "--prompt", "p",
        "--method", "add_difference", "--preset", "ramp_up", "--low", "0.2", "--check",
    )  # fmt: skip

    assert code == 0
    assert "  C: c.safetensors" in out
    assert "--preset ramp_up --low 0.2" in out


def test_the_seed_of_random_weights_is_said_and_in_the_ready_line(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    use_spawner(monkeypatch)

    code, out, _ = run(
        capsys, "--merge", str(first), str(second), "--prompt", "p", "--random-seed", "5", "--check"
    )

    assert code == 0
    assert "  Seed: 5" in out and "--random-seed 5 --out MERGED.safetensors" in out


def test_the_default_image_name_says_it_is_a_merge(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    spawner = use_spawner(monkeypatch)

    run(capsys, *merge_args(first, second))

    assert output_of(spawner.launches[0]).name == "merge_a_s42_20261115-103005.png"


def test_checkpoints_of_other_generations_are_refused_before_anything_starts(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home, 28, other=40)
    spawner = use_spawner(monkeypatch)

    code, _, err = run(capsys, *merge_args(first, second))

    assert code == 1
    assert "blocks" in err
    assert spawner.launches == [] and job_files(home) == []


def test_a_refused_merge_shows_no_ready_line_to_save_it(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home, 28, other=40)
    use_spawner(monkeypatch)

    code, out, err = run(capsys, *merge_args(first, second))

    assert code == 1
    assert "anima-merger merge" not in out + err
    assert "To keep it" not in out


def test_a_file_that_is_not_a_checkpoint_stops_with_the_message_of_merge(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, _ = sources(home)
    not_a_checkpoint = lora(home, "style.safetensors")
    spawner = use_spawner(monkeypatch)

    code, _, err = run(capsys, *merge_args(first, not_a_checkpoint))

    assert code == 1 and "LoRA" in err
    assert spawner.launches == [] and job_files(home) == []


def test_a_warning_of_merge_is_shown_and_the_run_goes_on(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, _ = sources(home)
    spawner = use_spawner(monkeypatch)

    code, out, _ = run(capsys, *merge_args(first, first))

    assert code == 0 and len(spawner.launches) == 1
    assert "warning: " in out and "chosen 2 times" in out


def test_a_lora_is_checked_against_the_block_count_of_the_merged_model(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home, 40, other=28)
    fits = lora(home, "fits.safetensors", blocks=40)
    short = lora(home, "short.safetensors", blocks=28)
    spawner = use_spawner(monkeypatch)

    code, out, err = run(capsys, *merge_args(first, second, "--lora", str(fits)))
    refused, _, refused_err = run(capsys, *merge_args(first, second, "--lora", str(short)))

    assert (code, err) == (0, "")
    assert "made for 40 blocks" in out
    assert refused == 1 and "anima-merger remap" in refused_err
    assert len(spawner.launches) == 1


def test_without_enough_ram_for_the_merge_the_ready_merge_line_is_given(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    spawner = use_spawner(monkeypatch)
    # a profile that keeps blocks in RAM: an image without the merge would start
    set_ram(monkeypatch, 6400 + 1024 + 200, gpu=SWAP_GPU_MIB)

    code, _, err = run(capsys, *merge_args(first, second, "--method", "slerp"))

    assert code == 1
    assert "RAM" in err and "to merge the checkpoints while the model loads" in err
    assert (
        f"anima-merger merge {first} {second} --method slerp --precision bf16 --weights=global=0.5 "
        "--out MERGED.safetensors" in err
    )
    assert "--model MERGED.safetensors" in err and "generate" in err
    assert spawner.launches == [] and job_files(home) == []


def test_without_enough_ram_even_for_no_merge_the_plain_message_is_given(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    use_spawner(monkeypatch)
    set_ram(monkeypatch, 500)

    code, _, err = run(capsys, *merge_args(first, second))

    assert code == 1
    assert "Not enough free system RAM" in err and "anima-merger merge" not in err


def test_weights_with_unusual_characters_get_no_ready_line(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    use_spawner(monkeypatch)
    set_ram(monkeypatch, 6400 + 1024 + 200, gpu=SWAP_GPU_MIB)

    code, _, err = run(
        capsys, "--merge", str(first), str(second), "--prompt", "p", "--weights", "global=0.5\n"
    )

    assert code == 1
    assert "unusual characters" in err and "anima-merger merge " not in err


def test_a_file_name_with_invisible_characters_is_refused_as_a_value(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first = checkpoint(home, "a\u202e.safetensors")
    second = checkpoint(home, "b.safetensors")
    spawner = use_spawner(monkeypatch)

    code, _, err = run(capsys, *merge_args(first, second))

    assert code == 2 and "control or invisible characters" in err
    assert spawner.launches == []


def test_the_file_is_removed_when_the_script_fails(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    present: list[int] = []

    def child(launch: Launch) -> FakeChild:
        present.append(len(job_files(home)))
        return FakeChild(["ERROR: The merge failed: a source changed"], 1)

    use_spawner(monkeypatch, child)

    code, out, err = run(capsys, *merge_args(first, second))

    assert code == 1 and "a source changed" in err
    assert present == [1] and job_files(home) == []
    assert "Image written" not in out


def test_the_file_is_removed_when_the_run_is_cancelled(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    use_spawner(monkeypatch, lambda launch: FakeChild(["MERGE: 1/9"], interrupt=True))

    code, _, err = run(capsys, *merge_args(first, second))

    assert code == 130 and "cancelled" in err
    assert job_files(home) == []


def test_the_file_is_removed_when_the_image_is_kept(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)

    def child(launch: Launch) -> FakeChild:
        partial = output_of(launch).with_name(output_of(launch).name + ".partial")
        return FakeChild(["PARTIAL: created", f"KEPT: {partial}"], 1)

    use_spawner(monkeypatch, child)

    code, _, err = run(capsys, *merge_args(first, second))

    assert code == 1 and "kept as" in err
    assert job_files(home) == []


def test_the_file_is_removed_when_the_script_cannot_be_started(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)

    def refuse(launch: Launch) -> FakeChild:
        raise ChildStartError("The generation could not be started")

    use_spawner(monkeypatch, refuse)

    code, _, err = run(capsys, *merge_args(first, second))

    assert code == 1 and "could not be started" in err
    assert job_files(home) == []


def test_a_file_that_cannot_be_removed_is_said(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    use_spawner(monkeypatch)
    monkeypatch.setattr("anima_merger.cli_generate.remove_job_file", lambda path: False)

    code, _, err = run(capsys, *merge_args(first, second))

    assert code == 0
    assert "could not be removed" in err and "merge-" in err
    job_files(home)[0].unlink()


def test_a_work_folder_that_cannot_be_made_stops_before_the_script(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    spawner = use_spawner(monkeypatch)
    data_dir(home).mkdir(parents=True)
    (data_dir(home) / "work").write_text("a file, not a folder")

    code, _, err = run(capsys, *merge_args(first, second))

    assert code == 1 and "work" in err
    assert spawner.launches == []


def test_the_json_of_the_job_has_no_other_data_than_the_merge(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    seen: list[dict[str, object]] = []

    def child(launch: Launch) -> FakeChild:
        seen.append(json.loads(Path(argument_after(launch, "--merge_job")).read_text()))
        return success_child(launch)

    use_spawner(monkeypatch, child)

    run(capsys, *merge_args(first, second))

    assert set(seen[0]) == {
        "sources", "method", "weights", "preset", "random_seed", "low", "high", "new_blocks",
        "blocks", "stamps",
    }  # fmt: skip


def merge_script(mode: str):  # type: ignore[no-untyped-def]
    """The fake script in a real process, given the file of the merge the app made."""

    def spawn(launch: Launch) -> object:
        output_of(launch).parent.mkdir(parents=True, exist_ok=True)
        fake = Launch(
            Path(sys.executable),
            (
                "-I",
                str(SCRIPT),
                mode,
                str(output_of(launch)),
                argument_after(launch, "--merge_job"),
            ),
            launch.env,
            output_of(launch).parent,
        )
        return spawn_process(fake)

    return spawn


def test_a_real_process_finds_the_file_of_the_merge_while_it_runs_and_it_is_gone_after(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    monkeypatch.setattr("anima_merger.cli_generate._SPAWN", merge_script("merge-ok"))

    code, out, err = run(capsys, *merge_args(first, second))

    assert (code, err) == (0, "")
    assert "Image written:" in out and job_files(home) == []


def test_a_real_process_that_fails_the_merge_is_its_message_and_the_file_is_gone(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    monkeypatch.setattr("anima_merger.cli_generate._SPAWN", merge_script("merge-error"))

    code, _, err = run(capsys, *merge_args(first, second))

    assert code == 1 and "a source changed while it was being read" in err
    assert job_files(home) == []


SPLIT_NAME = "model-00001-of-00002.safetensors"


def test_a_checkpoint_named_like_a_part_of_a_split_model_is_refused_with_model(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)
    split = checkpoint(home, SPLIT_NAME, 28)

    code, _, err = run(capsys, "--model", str(split), "--prompt", "p")

    assert code == 2
    assert "one part of a split model" in err and "-NNNNN-of-NNNNN.safetensors" in err
    assert "rename the file" in err
    assert spawner.launches == []


def test_a_first_source_named_like_a_part_of_a_split_model_is_refused_with_merge(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)
    split = checkpoint(home, SPLIT_NAME, 28)
    second = checkpoint(home, "b.safetensors", 28)

    code, _, err = run(capsys, *merge_args(split, second))

    assert code == 2 and "one part of a split model" in err
    assert spawner.launches == []


def test_another_source_may_have_such_a_name_and_a_name_with_of_alone_is_fine(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    first = checkpoint(home, "my-of-model.safetensors", 28)
    split = checkpoint(home, SPLIT_NAME, 28)

    code, _, _ = run(capsys, *merge_args(first, split))

    assert code == 0


def test_the_stamps_of_the_sources_are_taken_before_they_are_hashed(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.cli_generate_hashes import file_hashes as real_hashes

    first, second = sources(home)
    before = second.stat()
    seen: dict[str, object] = {}

    def hash_after_a_change(request: object) -> dict[str, str]:
        os.utime(second, ns=(before.st_atime_ns, before.st_mtime_ns + 3_000_000_000))
        return real_hashes(request)  # type: ignore[arg-type]

    monkeypatch.setattr("anima_merger.cli_generate.file_hashes", hash_after_a_change)

    def child(launch: Launch) -> FakeChild:
        seen["job"] = read_job_file(Path(argument_after(launch, "--merge_job")))
        return success_child(launch)

    use_spawner(monkeypatch, child)

    code, _, _ = run(capsys, *merge_args(first, second))

    job = seen["job"]
    assert code == 0
    stamps = job.stamps  # type: ignore[attr-defined]
    assert [s.mtime_ns for s in stamps] == [first.stat().st_mtime_ns, before.st_mtime_ns]
    assert [s.size for s in stamps] == [first.stat().st_size, before.st_size]
    assert stamps[1].mtime_ns != second.stat().st_mtime_ns  # the change came after the stamp


def old_job_file(home: Path, name: str, age_days: float) -> Path:
    work = data_dir(home) / "work"
    work.mkdir(parents=True, exist_ok=True)
    path = work / name
    path.write_text("{}")
    import time

    stamp = time.time() - age_days * 86400
    os.utime(path, (stamp, stamp))
    return path


def test_a_merge_run_removes_the_job_files_that_earlier_runs_left_and_nothing_else(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    use_spawner(monkeypatch)
    stale = old_job_file(home, "merge-0123.json", 3)
    young = old_job_file(home, "merge-4567.json", 0.5)
    other = old_job_file(home, "notes.txt", 30)

    code, _, err = run(capsys, *merge_args(first, second))

    assert (code, err) == (0, "")
    assert not stale.exists() and young.exists() and other.exists()


def test_a_run_without_a_merge_leaves_the_work_folder_alone(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    stale = old_job_file(home, "merge-0123.json", 3)

    code, _, _ = run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 0 and stale.exists()


def test_an_old_job_file_that_cannot_be_removed_is_a_warning_and_the_run_goes_on(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = sources(home)
    use_spawner(monkeypatch)
    stuck = old_job_file(home, "merge-0123.json", 3)
    monkeypatch.setattr(
        "anima_merger.cli_generate.remove_stale_job_files", lambda work_dir: [stuck]
    )

    code, _, err = run(capsys, *merge_args(first, second))

    assert code == 0
    assert f"warning: the old file {stuck} could not be removed; delete it by hand" in err
