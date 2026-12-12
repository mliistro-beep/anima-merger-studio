"""The parts of the generation script that need neither a GPU nor sd-scripts."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from anima_merger.preview.command import generation_launch
from anima_merger.preview.profile_choice import MemoryBudget
from anima_merger.preview.request import GenerationRequest, LoraUse
from anima_merger.preview.script_run import (
    EXIT_OK,
    EXIT_OUT_OF_MEMORY,
    ImageExists,
    PartialExists,
    Profile,
    create_partial,
    give_name,
    memory_note,
    parse_options,
    parse_profiles,
    partial_path,
    report_loras,
    try_profiles,
)
from anima_merger.runtime.paths import RuntimePaths

PROFILES = (
    Profile("standard", False, 0, False, 1024, 1024, 5300, 4150, 7621),
    Profile("block_swap", True, 26, False, 1024, 1024, 1440, 7250, 7250),
    Profile("low_vram", True, 26, True, 1024, 1024, 1300, 6400, 6400),
)


def budget(free_vram: int | None = 11000, ram: int | None = 12000) -> MemoryBudget:
    return MemoryBudget(free_vram, 512, ram, 1024)


class Said:
    def __init__(self) -> None:
        self.lines: list[tuple[str, str]] = []

    def __call__(self, kind: str, text: str) -> None:
        self.lines.append((kind, text))

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.lines]


def script_arguments(request: GenerationRequest) -> list[str]:
    launch = generation_launch(
        RuntimePaths(Path("/data"), "linux"),
        request,
        text_encoder=Path("/m/qwen.safetensors"),
        vae=Path("/m/vae.safetensors"),
        output=Path("/out/x.png"),
    )
    return list(launch.arguments[launch.arguments.index("--sd_scripts") :])


# --- the options the app passes --------------------------------------------------------------


@pytest.mark.parametrize("text", ["-lowres", "--steps 3", "a=b", "plain"])
def test_what_the_app_builds_is_what_the_script_reads(text: str) -> None:
    loras = (LoraUse(path=Path("/l/a.safetensors"), strength=0.5),)
    request = GenerationRequest(
        checkpoint=Path("/m/anima.safetensors"),
        blocks=40,
        prompt=text,
        negative_prompt=text,
        loras=loras,
        seed=7,
        sampler="euler",
    )

    options = parse_options(script_arguments(request))

    assert (options.prompt, options.negative_prompt) == (text, text)
    assert (options.dit, options.blocks) == ("/m/anima.safetensors", 40)
    assert (options.sd_scripts, options.qwen3) == ("/data/sd-scripts", "/m/qwen.safetensors")
    assert (options.steps, options.cfg, options.flow_shift) == (30, 6.5, 3.0)
    assert (options.seed, options.sampler, options.output) == (7, "euler", "/out/x.png")
    assert options.loras == (("/l/a.safetensors", 0.5),)
    assert (options.margin_mib, options.ram_margin_mib) == (512, 1024)
    assert [profile.name for profile in parse_profiles(options.profiles)] == [
        "standard",
        "block_swap",
        "low_vram",
    ]
    assert parse_profiles(options.profiles)[1].blocks_to_swap == 38


def test_a_lora_without_its_strength_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    arguments = script_arguments(
        GenerationRequest(checkpoint=Path("/m/a.safetensors"), blocks=28, prompt="x")
    )

    with pytest.raises(SystemExit):
        parse_options([*arguments, "--lora", "/l/a.safetensors"])

    assert "1 --lora but 0 --lora_multiplier" in capsys.readouterr().err


GOOD = {
    "name": "standard",
    "vae_tiling": False,
    "blocks_to_swap": 0,
    "text_encoder_cpu": False,
    "width": 1024,
    "height": 1024,
    "estimate_mib": 5300,
    "ram_mib": 4150,
    "cpu_ram_mib": 7621,
}


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "{}",
        '[{"name": "x"}]',
        "[3]",
        json.dumps([GOOD | {"width": "wide"}]),
        json.dumps([GOOD | {"estimate_mib": -1}]),
        json.dumps([GOOD | {"ram_mib": True}]),
        json.dumps([GOOD | {"vae_tiling": 1}]),
        json.dumps([GOOD | {"name": ""}]),
        json.dumps([GOOD | {"more": 1}]),
    ],
)
def test_profiles_that_cannot_be_read_are_refused(text: str) -> None:
    with pytest.raises(ValueError, match="profiles"):
        parse_profiles(text)


def test_an_empty_list_of_profiles_is_read_as_none() -> None:
    assert parse_profiles("[]") == ()


# --- trying the profiles ---------------------------------------------------------------------


def test_the_first_profile_that_works_ends_the_run() -> None:
    said = Said()
    tried: list[str] = []

    def attempt(profile: Profile) -> bool:
        tried.append(profile.name)
        return True

    assert try_profiles(PROFILES, budget(), attempt, said, "linux") == EXIT_OK
    assert tried == ["standard"]
    assert said.lines == [
        ("INFO", "11000 MiB of GPU memory free, 12000 MiB of RAM available"),
        ("PROFILE", "standard"),
    ]


def test_after_an_out_of_memory_the_next_lighter_profile_is_tried() -> None:
    said = Said()
    tried: list[str] = []

    def attempt(profile: Profile) -> bool:
        tried.append(profile.name)
        return profile.name == "low_vram"

    assert try_profiles(PROFILES, budget(), attempt, said, "linux") == EXIT_OK
    assert tried == ["standard", "block_swap", "low_vram"]
    assert ("WARN", "Out of GPU memory with standard, trying block_swap.") in said.lines


def test_when_every_profile_runs_out_the_run_fails_with_its_own_code() -> None:
    said = Said()

    code = try_profiles(PROFILES, budget(), lambda _profile: False, said, "linux")

    assert code == EXIT_OUT_OF_MEMORY
    assert said.lines[-1] == ("ERROR", "Out of GPU memory even with the lightest profile.")


def test_profiles_left_out_for_the_ram_are_named_when_the_others_run_out() -> None:
    said = Said()

    code = try_profiles(PROFILES, budget(ram=5200), lambda _profile: False, said, "linux")

    assert code == EXIT_OUT_OF_MEMORY
    assert said.kinds() == ["INFO", "PROFILE", "ERROR"]
    assert "the lighter profiles (block_swap, low_vram) need more system RAM" in said.lines[-1][1]


def test_nothing_is_tried_when_no_profile_fits_the_free_memory() -> None:
    said = Said()
    tried: list[str] = []

    def attempt(profile: Profile) -> bool:
        tried.append(profile.name)
        return True

    code = try_profiles(PROFILES, budget(free_vram=300), attempt, said, "linux")

    assert code == EXIT_OUT_OF_MEMORY
    assert tried == []
    assert said.lines == [
        ("ERROR", "Not enough free GPU memory: about 1812 MiB needed, 300 MiB free.")
    ]


def test_unknown_ram_is_a_warning_on_linux_only() -> None:
    on_linux, on_windows = Said(), Said()

    try_profiles(PROFILES, budget(ram=None), lambda _profile: True, on_linux, "linux")
    try_profiles(PROFILES, budget(ram=None), lambda _profile: True, on_windows, "win32")

    assert on_linux.kinds() == ["INFO", "WARN", "PROFILE"]
    assert on_windows.kinds() == ["INFO", "PROFILE"]


def test_the_memory_note_says_what_is_known() -> None:
    assert memory_note(budget(None, None)) == "No CUDA GPU, using the CPU, system RAM unknown"
    assert memory_note(budget(8000, 9000)) == (
        "8000 MiB of GPU memory free, 9000 MiB of RAM available"
    )


# --- the LoRAs -------------------------------------------------------------------------------


def lora_file(folder: Path, name: str, keys: list[str]) -> str:
    path = folder / name
    save_file({key: torch.zeros(1) for key in keys}, str(path))
    return str(path)


def test_what_happens_to_each_lora_is_said_before_generating(tmp_path: Path) -> None:
    kohya = lora_file(tmp_path, "kohya.safetensors", ["lora_unet_blocks_0_x.lora_down.weight"])
    peft = lora_file(
        tmp_path,
        "peft.safetensors",
        ["diffusion_model.blocks.0.x.lora_A.weight", "lora_te_layers_0_q.lora_up.weight", "odd"],
    )
    said = Said()

    assert report_loras(((kohya, 1.0), (peft, 0.5)), said)

    assert said.lines == [
        ("INFO", "peft.safetensors is a PEFT LoRA: its keys are renamed for sd-scripts in memory."),
        (
            "WARN",
            "The text encoder part of peft.safetensors is ignored: only its image model part "
            "is applied.",
        ),
        ("WARN", "1 key of peft.safetensors matches nothing in Anima and is ignored."),
    ]


def test_a_lora_that_cannot_be_read_stops_the_run(tmp_path: Path) -> None:
    broken = tmp_path / "broken.safetensors"
    broken.write_bytes(b"not a safetensors file")
    said = Said()

    assert not report_loras(((str(broken), 1.0),), said)
    assert not report_loras(((str(tmp_path / "missing.safetensors"), 1.0),), said)

    assert said.kinds() == ["ERROR", "ERROR"]
    assert "broken.safetensors" in said.lines[0][1]
    assert "missing.safetensors" in said.lines[1][1]


# --- the image file --------------------------------------------------------------------------


def test_the_image_is_written_next_to_its_place_and_then_named(tmp_path: Path) -> None:
    dest = tmp_path / "image.png"
    partial = partial_path(dest)
    partial.write_bytes(b"png")

    give_name(partial, dest)

    assert partial == tmp_path / "image.png.partial"
    assert dest.read_bytes() == b"png"
    assert not partial.exists()


def test_an_image_that_is_already_there_is_never_replaced(tmp_path: Path) -> None:
    dest = tmp_path / "image.png"
    dest.write_bytes(b"mine")
    partial = partial_path(dest)
    partial.write_bytes(b"png")

    with pytest.raises(ImageExists):
        give_name(partial, dest)

    assert dest.read_bytes() == b"mine"
    assert partial.read_bytes() == b"png"


def test_without_hard_links_the_image_is_renamed_and_still_not_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_hard_links(_source: Path, _target: Path) -> None:
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr("os.link", no_hard_links)
    dest = tmp_path / "image.png"
    partial = partial_path(dest)
    partial.write_bytes(b"png")

    give_name(partial, dest)

    assert dest.read_bytes() == b"png"
    partial.write_bytes(b"other")
    with pytest.raises(ImageExists):
        give_name(partial, dest)
    assert os.path.exists(partial)


def test_the_partial_file_is_created_new_and_private(tmp_path: Path) -> None:
    partial = partial_path(tmp_path / "image.png")

    with create_partial(partial) as handle:
        handle.write(b"png")

    assert partial.read_bytes() == b"png"
    assert partial.stat().st_mode & 0o777 == 0o600


def test_a_partial_file_that_is_already_there_is_never_touched(tmp_path: Path) -> None:
    partial = partial_path(tmp_path / "image.png")
    partial.write_bytes(b"theirs")

    with pytest.raises(PartialExists):
        create_partial(partial)

    assert partial.read_bytes() == b"theirs"


def test_a_planted_link_in_place_of_the_partial_file_is_not_followed(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"precious")
    partial = partial_path(tmp_path / "image.png")
    partial.symlink_to(victim)
    dangling = partial_path(tmp_path / "other.png")
    dangling.symlink_to(tmp_path / "not-yet")

    for planted in (partial, dangling):
        with pytest.raises(PartialExists):
            create_partial(planted)

    assert victim.read_bytes() == b"precious"
    assert not (tmp_path / "not-yet").exists()


def test_without_a_cuda_gpu_the_ram_of_a_model_kept_in_ram_is_what_counts() -> None:
    # standard fits on a GPU with this RAM, but on the CPU the model would stay in RAM
    ram = 4150 + 1024
    on_gpu, on_cpu = Said(), Said()

    assert try_profiles(PROFILES, budget(ram=ram), lambda _p: True, on_gpu, "linux") == EXIT_OK
    code = try_profiles(
        PROFILES, budget(free_vram=None, ram=ram), lambda _p: pytest.fail("tried"), on_cpu, "linux"
    )

    assert code == EXIT_OUT_OF_MEMORY
    assert on_cpu.kinds() == ["ERROR"] and "Not enough free system RAM" in on_cpu.lines[0][1]


def test_the_profiles_the_app_passes_can_be_read_back() -> None:
    entry = {
        "name": "standard",
        "vae_tiling": False,
        "blocks_to_swap": 0,
        "text_encoder_cpu": False,
        "width": 1024,
        "height": 1024,
        "estimate_mib": 5300,
        "ram_mib": 4150,
        "cpu_ram_mib": 7621,
    }

    assert parse_profiles(json.dumps([entry])) == (PROFILES[0],)
