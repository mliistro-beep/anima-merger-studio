"""`generate`: a run with a fake child process, from the command line to the image."""

import json
from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli import main
from anima_merger.cli_generate import run_generate
from anima_merger.cli_generate_plan import Hooks
from anima_merger.preview.command import Launch
from anima_merger.preview.run_process import KILL_GRACE_S
from tests.unit.generate_helpers import (
    NOW,
    FakeChild,
    checkpoint,
    data_dir,
    link_models,
    lora,
    make_home,
    settings_path,
    success_child,
    use_spawner,
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = make_home(tmp_path, monkeypatch)
    link_models(home)
    return home


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["generate", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _ask(asked: list[int | None], index: int | None) -> int:
    asked.append(index)
    return 11000


def argument_after(launch: Launch, option: str) -> str:
    return launch.arguments[launch.arguments.index(option) + 1]


def png_settings(launch: Launch) -> dict[str, object]:
    text = next(a for a in launch.arguments if a.startswith("--png_settings="))
    return json.loads(text.removeprefix("--png_settings="))  # type: ignore[no-any-return]


def generated(home: Path) -> Path:
    return data_dir(home) / "generated"


def test_a_run_makes_the_image_with_the_values_and_the_loras(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = checkpoint(home, "My Model.safetensors", blocks=40)
    style = lora(home, "style.safetensors", blocks=40)
    spawner = use_spawner(monkeypatch)

    code, out, err = run(
        capsys, "--model", str(model), "--prompt", "a cat", "--negative", "blurry",
        "--lora", str(style), "--strength", "0.8", "--seed", "7", "--steps", "20",
    )  # fmt: skip

    image = generated(home) / "My_Model_s7_20261115-103005.png"
    assert (code, err) == (0, "")
    assert image.read_bytes() == b"png"
    assert not (generated(home) / (image.name + ".partial")).exists()
    assert "Checkpoint: My Model.safetensors (anima-2.9b, 40 blocks)" in out
    assert "LoRA 1: style.safetensors, strength 0.8, made for 40 blocks" in out
    assert "Image: 1024x1024, 20 steps, CFG 6.5, sampler er_sde, flow shift 3, seed 7" in out
    assert f"Output: {image}" in out
    assert "Memory profile in use: standard" in out
    assert "11000 MiB of GPU memory free" in out
    assert out.rstrip().endswith(f"Image written: {image} (3 B)")
    launch = spawner.launches[0]
    assert launch.program == data_dir(home) / "venv" / "bin" / "python"
    assert argument_after(launch, "--dit") == str(model)
    assert argument_after(launch, "--blocks") == "40"
    assert argument_after(launch, "--lora") == str(style)
    assert argument_after(launch, "--lora_multiplier") == "0.8"
    assert argument_after(launch, "--steps") == "20"
    assert argument_after(launch, "--output") == str(image)
    assert "--prompt=a cat" in launch.arguments
    assert "--negative_prompt=blurry" in launch.arguments


def test_the_metadata_has_the_hashes_and_never_a_folder(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = checkpoint(home, blocks=28)
    style = lora(home, "style.safetensors")
    spawner = use_spawner(monkeypatch)

    run(capsys, "--model", str(model), "--prompt", "a cat", "--lora", str(style))

    launch = spawner.launches[0]
    parameters = next(a for a in launch.arguments if a.startswith("--png_parameters="))
    settings = png_settings(launch)
    assert "<lora:style:1.0>" in parameters
    assert set(settings["sha256"]) == {"anima.safetensors", "style.safetensors"}  # type: ignore[call-overload]
    assert all(len(digest) == 64 for digest in settings["sha256"].values())  # type: ignore[attr-defined]
    assert str(home) not in " ".join(a for a in launch.arguments if a.startswith("--png_"))


def test_no_hash_leaves_the_hashes_out(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)
    monkeypatch.setattr(
        "anima_merger.cli_generate.file_hashes", lambda request: pytest.fail("hashed")
    )

    code, _, _ = run(capsys, "--model", str(checkpoint(home)), "--prompt", "p", "--no-hash")

    assert code == 0
    assert "sha256" not in png_settings(spawner.launches[0])


def test_two_loras_with_the_same_name_in_two_folders_keep_their_own_hashes(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (home / "one").mkdir()
    (home / "two").mkdir()
    first = lora(home / "one", "same.safetensors", seed=1, values="random")
    second = lora(home / "two", "same.safetensors", seed=2, values="random")
    spawner = use_spawner(monkeypatch)

    run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p",
        "--lora", str(first), "--lora", str(second), "--lora", str(first),
    )  # fmt: skip

    hashes = png_settings(spawner.launches[0])["sha256"]
    assert set(hashes) == {"anima.safetensors", "same.safetensors", "same.safetensors (2)"}  # type: ignore[call-overload]


def test_out_is_where_the_image_goes(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    target = home / "mine.png"

    code, out, _ = run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p", "--out", str(target)
    )

    assert code == 0
    assert target.read_bytes() == b"png"
    assert f"Image written: {target}" in out


@pytest.mark.parametrize("existing", ["mine.png", "mine.png.partial"])
def test_an_existing_file_or_unfinished_file_refuses_the_name_and_starts_nothing(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, existing: str
) -> None:
    spawner = use_spawner(monkeypatch)
    (home / existing).write_bytes(b"mine")

    code, _, err = run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p", "--out", str(home / "mine.png")
    )

    assert code == 1
    assert "Nothing was started" in err
    assert spawner.launches == []
    assert (home / existing).read_bytes() == b"mine"


def test_an_unfinished_file_refusal_says_what_to_do(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    (home / "mine.png.partial").write_bytes(b"x")

    _, _, err = run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p", "--out", str(home / "mine.png")
    )

    assert "an unfinished image of an earlier run is here" in err
    assert "choose another name" in err


def test_an_output_folder_that_does_not_exist_is_refused(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)

    code, _, err = run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p",
        "--out", str(home / "nowhere" / "a.png"),
    )  # fmt: skip

    assert code == 1
    assert "destination folder does not exist" in err


def test_a_name_that_is_taken_gets_a_number_and_nothing_is_replaced(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    generated(home).mkdir(parents=True)
    taken = generated(home) / "anima_s42_20261115-103005.png"
    taken.write_bytes(b"old")

    code, out, _ = run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 0
    assert taken.read_bytes() == b"old"
    assert (generated(home) / "anima_s42_20261115-103005-2.png").read_bytes() == b"png"
    assert "anima_s42_20261115-103005-2.png" in out


def test_the_folder_of_the_images_in_the_settings_is_used(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    images = home / "pictures"
    images.mkdir()
    settings_path(home).write_text(
        json.dumps({**json.loads(settings_path(home).read_text()), "images_dir": str(images)})
    )

    code, _, _ = run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 0
    assert (images / "anima_s42_20261115-103005.png").exists()
    assert not generated(home).exists()


@pytest.mark.parametrize("kind", ["file", "read-only"])
def test_a_folder_of_the_images_that_cannot_be_used_is_refused(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    use_spawner(monkeypatch)
    place = home / "pictures"
    if kind == "file":
        place.write_bytes(b"x")
    else:
        place.mkdir()
        monkeypatch.setattr("os.access", lambda *a, **k: False)
    settings_path(home).write_text(
        json.dumps({**json.loads(settings_path(home).read_text()), "images_dir": str(place)})
    )

    code, _, err = run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 1
    assert ("not a folder" if kind == "file" else "not writable") in err


def test_the_graphics_card_of_the_settings_is_used(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)
    asked: list[int | None] = []
    monkeypatch.setattr(
        "anima_merger.cli_generate._HOOKS",
        Hooks(lambda: NOW, lambda index: _ask(asked, index), lambda: 16000),
    )
    settings_path(home).write_text(
        json.dumps({**json.loads(settings_path(home).read_text()), "gpu_index": 1})
    )

    run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert asked == [1]
    assert spawner.launches[0].env["CUDA_VISIBLE_DEVICES"] == "1"


def test_without_a_card_in_the_settings_the_first_is_asked_and_none_is_forced(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)

    run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert "CUDA_VISIBLE_DEVICES" not in spawner.launches[0].env


def test_the_script_runs_with_no_shell_and_the_working_folder_of_the_data(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)

    run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    launch = spawner.launches[0]
    assert launch.arguments[:5] == ("-I", "-u", "-B", "-m", "anima_merger.runtime_scripts.generate")
    assert launch.working_dir == data_dir(home)


def test_warnings_of_the_script_are_shown_and_a_note_already_said_is_not_repeated(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    style = lora(home, "style.safetensors", text_encoder=True)
    note = (
        "The text encoder part of style.safetensors is ignored: "
        "only its image model part is applied."
    )

    def child(launch: Launch) -> FakeChild:
        done = success_child(launch)
        done.lines_said = [
            f"WARN: {note}",
            "WARN: Out of GPU memory with standard, trying block_swap.",
            "PROFILE: block_swap",
            *done.lines_said,
        ]
        return done

    use_spawner(monkeypatch, child)

    code, out, _ = run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p", "--lora", str(style)
    )

    assert code == 0
    assert out.count("The text encoder part of style.safetensors is ignored") == 1
    assert f"warning: {note} (certo)" in out
    assert "warning: Out of GPU memory with standard, trying block_swap." in out
    assert "Memory profile in use: block_swap" in out


def test_a_peft_lora_is_used_and_said_to_be_renamed(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    style = lora(home, "peft.safetensors", fmt="peft")

    code, out, _ = run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p", "--lora", str(style)
    )

    assert code == 0
    assert "PEFT format, renamed in memory" in out


def test_the_warnings_about_the_data_folder_are_shown(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    monkeypatch.setattr(
        "anima_merger.cli_generate_context.check_data_dir_access", lambda paths: ("a warning",)
    )

    code, _, err = run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert (code, err) == (0, "a warning\n")


def test_a_settings_file_that_cannot_be_read_is_an_error_with_advice(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)
    settings_path(home).write_text("{ not json")

    code, _, err = run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 1
    assert "settings" in err
    assert spawner.launches == []


def test_a_closed_pipe_stops_the_script_before_the_error_goes_on(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)

    def closed(*args: object, **kwargs: object) -> None:
        raise BrokenPipeError

    monkeypatch.setattr("anima_merger.cli_generate_report.print_lines", closed)
    args = cli._parse(["generate", "--model", str(checkpoint(home)), "--prompt", "p"])

    with pytest.raises(BrokenPipeError):
        run_generate(args)

    assert spawner.children[0].stopped_with == [KILL_GRACE_S]  # type: ignore[attr-defined]
