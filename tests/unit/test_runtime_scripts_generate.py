"""The generation script, as far as it goes without a GPU, sd-scripts and Pillow."""

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from anima_merger.preview.script_run import ImageExists, Profile, parse_options, parse_profiles
from anima_merger.runtime_scripts import generate

PROFILE = {
    "name": "standard",
    "vae_tiling": False,
    "blocks_to_swap": 0,
    "text_encoder_cpu": False,
    "width": 1024,
    "height": 1024,
    "estimate_mib": 1,
    "ram_mib": 1,
}
LIGHT = PROFILE | {"name": "low_vram", "blocks_to_swap": 26}


def arguments(profiles: str, *more: str) -> list[str]:
    return [
        "generate",
        "--sd_scripts", "/none", "--dit", "/m/a.safetensors", "--blocks", "40",
        "--qwen3", "/m/q.safetensors", "--vae", "/m/v.safetensors", "--output", "/out/x.png",
        "--prompt=a cat", "--profiles", profiles, *more,
    ]  # fmt: skip


def run_main(monkeypatch: pytest.MonkeyPatch, profiles: str, *more: str) -> int:
    monkeypatch.setattr(sys, "argv", arguments(profiles, *more))
    return generate.main()


def test_without_profiles_nothing_is_loaded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_main(monkeypatch, "[]") == 1

    assert capsys.readouterr().out == "ERROR: No memory profile given.\n"


def test_profiles_that_cannot_be_read_are_an_error_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_main(monkeypatch, "not json") == 1

    assert capsys.readouterr().out.startswith("ERROR: the memory profiles cannot be read")


def test_a_lora_that_cannot_be_read_stops_before_sd_scripts_is_loaded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    missing = str(tmp_path / "missing.safetensors")

    code = run_main(monkeypatch, json.dumps([PROFILE]), "--lora", missing, "--lora_multiplier", "1")

    assert code == 1
    assert capsys.readouterr().out.startswith(f"ERROR: The LoRA {missing} cannot be read")
    assert "anima_minimal_inference" not in sys.modules


def test_an_image_that_is_already_there_is_said_before_anything_is_loaded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    taken = tmp_path / "x.png"
    taken.write_bytes(b"mine")
    monkeypatch.setattr(sys, "argv", [*arguments(json.dumps([PROFILE])), "--output", str(taken)])

    assert generate.main() == 1

    assert capsys.readouterr().out == (
        f"ERROR: There is already a file named {taken}: it was not replaced.\n"
    )
    assert taken.read_bytes() == b"mine"


def run_with(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: BaseException) -> int:
    """main() with sd-scripts replaced by an empty module and a run that fails with `error`."""
    monkeypatch.setitem(sys.modules, "anima_minimal_inference", types.ModuleType("fake"))

    def failing(_ami: Any, _options: Any, _profiles: Any) -> int:
        raise error

    monkeypatch.setattr(generate, "run", failing)
    monkeypatch.setattr(sys, "path", list(sys.path))
    output = str(tmp_path / "new.png")
    monkeypatch.setattr(sys, "argv", [*arguments(json.dumps([PROFILE])), "--output", output])
    return generate.main()


def test_a_name_taken_while_the_image_was_made_is_an_error_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert run_with(monkeypatch, tmp_path, ImageExists("x")) == 1

    assert "it was not replaced" in capsys.readouterr().out


def test_a_failure_of_sd_scripts_is_an_error_line_not_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    error = RuntimeError("Unexpected keys in checkpoint:\n blocks.28.x " + "y" * 2000)

    assert run_with(monkeypatch, tmp_path, error) == 1

    out = capsys.readouterr().out
    assert out.startswith(
        "ERROR: The generation failed (RuntimeError): Unexpected keys in checkpoint: blocks.28.x"
    )
    assert len(out) < 700 and out.count("\n") == 1


def fake_run(monkeypatch: pytest.MonkeyPatch, outcomes: dict[str, BaseException | None]) -> int:
    """Run the script's loop with a generation that fails as told for each profile."""
    options = parse_options(arguments(json.dumps([PROFILE, LIGHT]))[1:])
    profiles = parse_profiles(options.profiles)

    def fake_generate(_ami: Any, _options: Any, profile: Profile, _device: Any) -> None:
        error = outcomes[profile.name]
        if error is not None:
            raise error

    monkeypatch.setattr(generate, "generate", fake_generate)
    monkeypatch.setattr(generate, "_set_strategies", lambda _options: None)
    monkeypatch.setattr(generate, "_free_mib", lambda _device: 20000)
    monkeypatch.setattr(generate, "_available_ram_mib", lambda: 20000)
    return generate.run(object(), options, profiles)


def test_a_profile_that_runs_out_of_memory_is_followed_by_the_next(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = fake_run(monkeypatch, {"standard": torch.OutOfMemoryError(), "low_vram": None})

    assert code == 0
    assert capsys.readouterr().out.splitlines() == [
        "INFO: 20000 MiB of GPU memory free, 20000 MiB of RAM available",
        "PROFILE: standard",
        "WARN: Out of GPU memory with standard, trying low_vram.",
        "PROFILE: low_vram",
        "IMAGE: /out/x.png",
    ]


def test_when_every_profile_runs_out_the_exit_code_says_so(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out_of_memory = torch.OutOfMemoryError()

    code = fake_run(monkeypatch, {"standard": out_of_memory, "low_vram": out_of_memory})

    assert code == 3
    assert capsys.readouterr().out.splitlines()[-1] == (
        "ERROR: Out of GPU memory even with the lightest profile."
    )


def test_while_the_dit_loads_sd_scripts_builds_it_with_the_block_count_of_the_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def original(**config: Any) -> dict[str, Any]:
        return config

    models = types.ModuleType("library.anima_models")
    models.Anima = original  # type: ignore[attr-defined]
    library = types.ModuleType("library")
    library.anima_models = models  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "library", library)
    monkeypatch.setitem(sys.modules, "library.anima_models", models)

    # The design depends on sd-scripts building the model as `anima_models.Anima(**config)`,
    # through the module attribute (library/anima_utils.py at the pinned commit): a later
    # commit that imports the class by name would need another way, and the real runs of
    # M3.5b are what proves the load.
    with generate._block_count(40):
        built = models.Anima(num_blocks=28, num_heads=16)

    assert built == {"num_blocks": 40, "num_heads": 16}
    assert models.Anima is original


def test_while_the_dit_loads_peft_keys_are_renamed_and_other_files_are_left_as_read() -> None:
    files = {
        "peft": {"diffusion_model.blocks.0.x.lora_A.weight": 1, "odd": 2},
        "kohya": {"lora_unet_blocks_0_x.lora_down.weight": 3},
    }
    ami = types.SimpleNamespace(load_file=lambda name: files[name])
    original = ami.load_file

    with generate._peft_loras_renamed(ami):
        peft, kohya = ami.load_file("peft"), ami.load_file("kohya")

    assert peft == {"lora_unet_blocks_0_x.lora_down.weight": 1, "odd": 2}
    assert kohya is files["kohya"]
    assert ami.load_file is original
