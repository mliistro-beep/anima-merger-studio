"""`generate`: what is checked before anything starts, and `--check`."""

import os
from pathlib import Path

import pytest

import anima_merger
from anima_merger.cli import main
from anima_merger.cli_generate_plan import Hooks
from anima_merger.core.remap_stamp import FROM_KEY, TO_KEY
from anima_merger.runtime.model_check import verify_model_file
from anima_merger.runtime.settings import load_settings, save_settings, with_linked_model
from tests.unit import generate_helpers as helpers
from tests.unit.generate_helpers import (
    NOW,
    checkpoint,
    link_models,
    lora,
    make_home,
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


def _record(seen: list[tuple[object, ...]], args: tuple[object, ...]) -> bool:
    seen.append(args)
    return False


def hooks(monkeypatch: pytest.MonkeyPatch, gpu: int | None, ram: int | None) -> None:
    monkeypatch.setattr(
        "anima_merger.cli_generate._HOOKS", Hooks(lambda: NOW, lambda i: gpu, lambda: ram)
    )


def test_a_lora_of_fewer_blocks_is_refused_with_the_ready_remap_line(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)
    model = checkpoint(home, blocks=40)
    style = lora(home, "my style.safetensors", blocks=28)

    code, _, err = run(capsys, "--model", str(model), "--prompt", "p", "--lora", str(style))

    assert code == 1
    assert "LoRA 1 (my style.safetensors) was made for 28 blocks (a guess: " in err
    assert "but the checkpoint has 40 blocks" in err
    assert (
        f"anima-merger remap '{style}' --blocks 40 --out '{home}/my style-40blocks.safetensors'"
    ) in err
    assert "Nothing was started" in err
    assert spawner.launches == []


def test_a_lora_made_for_more_blocks_cannot_be_moved_down(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)
    style = lora(home, "big.safetensors", blocks=40)

    code, _, err = run(
        capsys, "--model", str(checkpoint(home, blocks=28)), "--prompt", "p", "--lora", str(style)
    )

    assert code == 1
    assert "was made for 40 blocks" in err
    assert "but the checkpoint has 28 blocks" in err
    assert "cannot be moved to fewer blocks: use a checkpoint of 40 blocks" in err
    assert "anima-merger remap" not in err
    assert spawner.launches == []


def test_a_lora_with_the_remap_stamp_of_the_checkpoint_generation_is_used(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    style = lora(home, "moved.safetensors", metadata={FROM_KEY: "28", TO_KEY: "40"})

    code, out, _ = run(
        capsys, "--model", str(checkpoint(home, blocks=40)), "--prompt", "p", "--lora", str(style)
    )

    assert code == 0
    assert "made for 40 blocks (from the remap stamp of the file)" in out


def test_a_lora_of_the_same_generation_with_no_stamp_is_used_and_called_a_guess(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)

    code, out, _ = run(
        capsys,
        "--model", str(checkpoint(home)), "--prompt", "p",
        "--lora", str(lora(home)),
    )  # fmt: skip

    assert code == 0
    assert "made for 28 blocks (the smallest that holds its blocks: a guess, probabile)" in out


def test_every_lora_that_cannot_be_used_is_listed(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    first = lora(home, "a.safetensors", blocks=28)
    ok = lora(home, "b.safetensors", blocks=40)
    missing = home / "c.safetensors"

    code, out, err = run(
        capsys, "--model", str(checkpoint(home, blocks=40)), "--prompt", "p",
        "--lora", str(first), "--lora", str(ok), "--lora", str(missing),
    )  # fmt: skip

    assert code == 1
    assert "LoRA 1: not usable" in out and "LoRA 2: style" not in out
    assert "LoRA 1 (a.safetensors) was made for 28 blocks" in err
    assert "LoRA 3 (c.safetensors)" in err and "was not found" in err


def test_a_file_that_is_not_a_lora_is_refused_with_the_reason(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)

    code, _, err = run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p",
        "--lora", str(checkpoint(home, "other.safetensors")),
    )  # fmt: skip

    assert code == 1
    assert "LoRA 1 (other.safetensors)" in err


def test_a_lora_that_is_not_a_safetensors_file_is_a_usage_error(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)

    code, _, err = run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p", "--lora", str(home / "x.ckpt")
    )

    assert code == 2
    assert "rename it to end in .safetensors" in err
    assert "Correct them and try again" in err


def test_a_file_that_is_not_an_anima_checkpoint_is_refused_with_the_typed_error(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)

    code, _, err = run(capsys, "--model", str(lora(home, "style.safetensors")), "--prompt", "p")

    assert code == 1
    assert "error:" in err and "LoRA" in err
    assert spawner.launches == []


def test_a_model_file_that_does_not_exist_is_an_error_with_advice(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, "--model", str(home / "none.safetensors"), "--prompt", "p")

    assert code == 1
    assert "was not found" in err


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (("--width", "1000"), "multiple of 32"),
        (("--height", "128"), "greater than or equal to 256"),
        (("--steps", "0"), "steps"),
        (("--cfg", "nan"), "cfg"),
        (("--flow-shift", "0"), "flow_shift"),
        (("--seed", "-1"), "seed"),
        (("--prompt", ""), "prompt"),
    ],
)
def test_values_out_of_their_limits_are_a_usage_error_that_says_which(
    home: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    options: tuple[str, str],
    expected: str,
) -> None:
    spawner = use_spawner(monkeypatch)
    arguments = ["--model", str(checkpoint(home)), "--prompt", "p"]
    if options[0] == "--prompt":
        arguments = ["--model", arguments[1], "--prompt", ""]
    else:
        arguments += list(options)

    code, _, err = run(capsys, *arguments)

    assert code == 2
    assert expected in err
    assert "Correct them and try again" in err
    assert spawner.launches == []


def test_a_strength_out_of_its_limits_is_a_usage_error(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    style = lora(home)

    code, _, err = run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p",
        "--lora", str(style), "--strength", "11",
    )  # fmt: skip

    assert code == 2
    assert "strength" in err


@pytest.mark.parametrize(
    ("only", "words"),
    [
        ({"encoder": False}, "Text encoder Qwen3 0.6B is not linked"),
        ({"vae": False}, "VAE is not linked"),
    ],
)
def test_a_missing_model_stops_the_run_and_names_the_models_commands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    only: dict[str, bool],
    words: str,
) -> None:
    home = make_home(tmp_path, monkeypatch)
    link_models(home, **only)
    spawner = use_spawner(monkeypatch)

    code, _, err = run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 1
    assert words in err
    assert "anima-merger models link " in err and "anima-merger models download " in err
    assert "Nothing was started" in err
    assert spawner.launches == []


def test_a_linked_file_that_is_gone_or_changed_says_what_to_do(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    encoder, vae = (
        home / "models-linked" / "encoder.safetensors",
        home / "models-linked" / "vae.safetensors",
    )
    encoder.write_bytes(b"changed!")
    os.utime(encoder, (1, 1))
    vae.rename(vae.with_name("moved.safetensors"))

    code, _, err = run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 1
    assert "changed since it was checked" in err and "anima-merger models verify" in err
    assert "is linked but the file is gone" in err and "Put it back" in err


def test_a_lora_with_an_uppercase_suffix_is_refused_before_anything_starts(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)
    upper = lora(home, "style.SAFETENSORS")

    code, _, err = run(
        capsys, "--model", str(checkpoint(home)), "--prompt", "p", "--lora", str(upper)
    )

    assert code == 2
    assert "rename it to" in err and ".safetensors" in err
    assert spawner.launches == []


def test_a_linked_model_with_an_uppercase_suffix_is_a_problem_that_says_to_rename_it(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    upper = home / "models-linked" / "VAE.SAFETENSORS"
    upper.write_bytes(helpers.VAE_BYTES)
    settings = load_settings(helpers.settings_path(home))
    link = verify_model_file(helpers.VAE, upper)
    save_settings(helpers.settings_path(home), with_linked_model(settings, link))

    code, _, err = run(capsys, "--check", "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 1
    assert "VAE" in err and "Rename the file to end in .safetensors" in err
    assert "anima-merger models link vae" in err


def test_an_incomplete_runtime_stops_the_run_and_says_to_run_the_setup(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)
    monkeypatch.setattr("anima_merger.cli_generate_plan.install_pending", lambda *a: True)

    code, _, err = run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 1
    assert "Run 'anima-merger setup' to install it" in err
    assert spawner.launches == []


def test_the_runtime_is_looked_at_with_the_version_of_the_app(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_spawner(monkeypatch)
    seen: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        "anima_merger.cli_generate_plan.install_pending", lambda *a: _record(seen, a)
    )

    run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    paths, source, version = seen[0]
    assert paths.root == helpers.data_dir(home)  # type: ignore[attr-defined]
    assert (Path(str(source)) / "pyproject.toml").is_file()
    assert version == anima_merger.__version__


def test_with_no_runtime_installed_the_real_check_says_to_run_the_setup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = make_home(tmp_path, monkeypatch)
    monkeypatch.undo()  # the real install_pending, with the scratch home set again
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR", raising=False)
    monkeypatch.setattr(
        "anima_merger.cli_generate._HOOKS", Hooks(lambda: NOW, lambda i: 9000, lambda: 9000)
    )

    code, _, err = run(capsys, "--check", "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 1
    assert "anima-merger setup" in err


def test_check_says_what_would_be_used_and_starts_nothing(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_spawner(monkeypatch)
    monkeypatch.setattr(
        "anima_merger.cli_generate.file_hashes", lambda request: pytest.fail("hashed")
    )
    style = lora(home, "style.safetensors", blocks=40, text_encoder=True)

    code, out, err = run(
        capsys, "--check", "--model", str(checkpoint(home, blocks=40)), "--prompt", "p",
        "--lora", str(style), "--strength", "0.7",
    )  # fmt: skip

    assert (code, err) == (0, "")
    assert "Checkpoint: anima.safetensors (anima-2.9b, 40 blocks)" in out
    assert "LoRA 1: style.safetensors, strength 0.7, made for 40 blocks" in out
    assert "warning: The text encoder part of style.safetensors is ignored" in out
    assert "Text encoder Qwen3 0.6B: " in out and "VAE: " in out
    assert "Memory profile: standard" in out
    assert "it needs about 6366 MiB of GPU memory and 4150 MiB of RAM (probabile)" in out
    assert "free now: GPU 11000 MiB, RAM 16000 MiB" in out
    assert out.rstrip().endswith("(--check).")
    assert "An image could be made" in out
    assert spawner.launches == []
    assert not (home / "share" / "anima-merger-studio" / "generated").exists()


def test_check_lists_every_problem_at_once_and_exits_with_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = make_home(tmp_path, monkeypatch)
    monkeypatch.setattr("anima_merger.cli_generate_plan.install_pending", lambda *a: True)
    hooks(monkeypatch, 1000, 16000)
    spawner = use_spawner(monkeypatch)

    code, out, err = run(
        capsys, "--check", "--model", str(checkpoint(home)), "--prompt", "p",
        "--lora", str(home / "gone.safetensors"),
    )  # fmt: skip

    assert code == 1
    assert "anima-merger setup" in err
    assert err.count("is not linked") == 2
    assert "gone.safetensors" in err
    assert "Not enough free GPU memory" in err and "Close the programs that use the GPU" in err
    assert "Memory profile: none fits" in out
    assert "The image cannot be made yet: 5 problems above" in out
    assert spawner.launches == []


def test_check_with_one_problem_says_problem_in_the_singular(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("anima_merger.cli_generate_plan.install_pending", lambda *a: True)

    code, out, _ = run(capsys, "--check", "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 1
    assert "1 problem above" in out


def test_check_is_a_usage_error_check_too_when_the_values_are_wrong(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(
        capsys, "--check", "--model", str(checkpoint(home)), "--prompt", "p", "--width", "300"
    )

    assert code == 2
    assert "multiple of 32" in err


@pytest.mark.parametrize(
    ("gpu", "ram", "profile"),
    [
        (11000, 16000, "standard"),
        (3000, 16000, "block_swap"),
        (1900, 16000, "low_vram"),
        (None, 16000, "standard"),
        (11000, None, "standard"),
    ],
)
def test_check_picks_the_profile_for_the_memory_free_now(
    home: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    gpu: int | None,
    ram: int | None,
    profile: str,
) -> None:
    hooks(monkeypatch, gpu, ram)

    code, out, _ = run(capsys, "--check", "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 0
    assert f"Memory profile: {profile} (" in out
    shown_gpu = "not known" if gpu is None else f"{gpu} MiB"
    shown_ram = "not known" if ram is None else f"{ram} MiB"
    assert f"free now: GPU {shown_gpu}, RAM {shown_ram}" in out


def test_not_enough_ram_stops_a_run_before_the_files_are_hashed(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks(monkeypatch, 11000, 2000)
    spawner = use_spawner(monkeypatch)
    monkeypatch.setattr("anima_merger.cli_generate.file_hashes", lambda r: pytest.fail("hashed"))

    code, _, err = run(capsys, "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 1
    assert "Not enough free system RAM" in err and "Close other programs." in err
    assert "Close the programs that use the GPU" not in err
    assert spawner.launches == []


@pytest.mark.parametrize(
    ("gpu", "label"),
    [(11000, "probabile"), (4000, "da verificare su Anima"), (None, "da verificare su Anima")],
)
def test_the_memory_label_of_52_blocks_is_not_a_certainty(
    home: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    gpu: int | None,
    label: str,
) -> None:
    hooks(monkeypatch, gpu, 16000)  # measured with the standard profile on a GPU only
    code, out, _ = run(
        capsys, "--check", "--model", str(checkpoint(home, blocks=52)), "--prompt", "p"
    )

    assert code == 0
    assert f" MiB of RAM ({label})" in out


def test_without_a_usable_gpu_the_summary_and_check_warn_that_the_cpu_would_be_used(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks(monkeypatch, None, 16000)

    code, out, _ = run(capsys, "--check", "--model", str(checkpoint(home)), "--prompt", "p")

    assert code == 0
    warning = next(line for line in out.splitlines() if line.startswith("warning: no usable GPU"))
    assert "on the CPU" in warning and "hours (probabile)" in warning
    assert "is certo" in warning
    assert "driver is installed" in warning and "gpu_index" in warning


def test_with_a_gpu_there_is_no_cpu_warning(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = run(capsys, "--check", "--model", str(checkpoint(home)), "--prompt", "p")

    assert "no usable GPU" not in out
