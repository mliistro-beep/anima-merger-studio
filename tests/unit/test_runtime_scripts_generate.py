"""The generation script, as far as it goes without a GPU, sd-scripts and Pillow."""

import json
import sys
import types
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest
import torch

from anima_merger.preview.script_run import (
    ImageExists,
    PartialExists,
    Profile,
    parse_options,
    parse_profiles,
)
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
    "cpu_ram_mib": 1,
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

    out = capsys.readouterr().out
    assert "was not replaced" in out and "new.png.partial" in out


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
    monkeypatch.setattr(generate, "set_strategies", lambda _options: None)
    monkeypatch.setattr(generate, "free_mib", lambda _device: 20000)
    monkeypatch.setattr(generate, "system_ram_mib", lambda: 20000)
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


class FakeImage:
    def save(self, target: Any, format: str, pnginfo: Any) -> None:
        target.write(b"png")


def fake_pillow(monkeypatch: pytest.MonkeyPatch) -> None:
    image = types.ModuleType("PIL.Image")
    image.fromarray = lambda _array: FakeImage()  # type: ignore[attr-defined]
    plugin = types.ModuleType("PIL.PngImagePlugin")
    plugin.PngInfo = lambda: types.SimpleNamespace(add_itxt=lambda key, text: None)  # type: ignore[attr-defined]
    package = types.ModuleType("PIL")
    package.Image = image  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "PIL", package)
    monkeypatch.setitem(sys.modules, "PIL.Image", image)
    monkeypatch.setitem(sys.modules, "PIL.PngImagePlugin", plugin)


PIXELS = torch.zeros(3, 2, 2)


def test_the_image_is_made_as_a_new_partial_that_is_announced_then_named(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake_pillow(monkeypatch)
    output = tmp_path / "out.png"

    generate.save(PIXELS, output, {})

    assert output.read_bytes() == b"png"
    assert not (tmp_path / "out.png.partial").exists()
    assert capsys.readouterr().out == "PARTIAL: created\n"


def test_a_partial_of_someone_else_stops_the_script_and_is_not_touched(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake_pillow(monkeypatch)
    output = tmp_path / "out.png"
    (tmp_path / "out.png.partial").write_bytes(b"theirs")

    with pytest.raises(PartialExists):
        generate.save(PIXELS, output, {})

    assert (tmp_path / "out.png.partial").read_bytes() == b"theirs"
    assert capsys.readouterr().out == ""  # it did not create the file: the app must not delete it


def test_a_name_taken_after_the_image_was_made_keeps_it_and_says_so(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fake_pillow(monkeypatch)
    output = tmp_path / "out.png"
    output.write_bytes(b"mine")

    with pytest.raises(ImageExists):
        generate.save(PIXELS, output, {})

    assert output.read_bytes() == b"mine"
    assert (tmp_path / "out.png.partial").read_bytes() == b"png"
    assert capsys.readouterr().out.splitlines() == [
        "PARTIAL: created",
        f"KEPT: {tmp_path / 'out.png.partial'}",
    ]


def test_a_partial_that_was_there_is_an_error_line_that_says_nothing_was_changed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert run_with(monkeypatch, tmp_path, PartialExists("x")) == 1

    out = capsys.readouterr().out
    assert out.startswith("ERROR: ") and ".partial" in out and "left as it is" in out


UP_0 = "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight"
UP_1 = "lora_unet_blocks_1_self_attn_q_proj.lora_up.weight"


def scaling(path: str = "scaled", blocks: tuple[int, ...] = (0,), value: float = 0.0) -> Any:
    from anima_merger.preview.lora_block_scale import LoraBlockScaling

    return LoraBlockScaling(path, blocks, value, 28)


def test_while_the_dit_loads_the_chosen_blocks_of_the_chosen_lora_are_scaled() -> None:
    files = {"scaled": {UP_0: 2.0, UP_1: 2.0}, "other": {UP_0: 2.0}}
    ami = types.SimpleNamespace(load_file=lambda name: dict(files[name]))
    original = ami.load_file

    with generate._lora_blocks_scaled(ami, (scaling(value=0.5),)):
        scaled, other = ami.load_file("scaled"), ami.load_file("other")

    assert scaled == {UP_0: 1.0, UP_1: 2.0} and other == {UP_0: 2.0}
    assert ami.load_file is original


def test_the_scaling_comes_after_the_renaming_of_peft_keys() -> None:
    peft = {"diffusion_model.blocks.0.self_attn.q_proj.lora_B.weight": 4.0}
    ami = types.SimpleNamespace(load_file=lambda name: dict(peft))

    with generate._peft_loras_renamed(ami), generate._lora_blocks_scaled(ami, (scaling(),)):
        loaded = ami.load_file("scaled")

    assert loaded == {UP_0: 0.0}


def test_no_scaling_leaves_the_loader_alone() -> None:
    ami = types.SimpleNamespace(load_file=lambda name: {})
    original = ami.load_file

    with generate._lora_blocks_scaled(ami, ()):
        assert ami.load_file is original


def test_a_load_that_never_read_the_scaled_lora_is_an_error() -> None:
    from anima_merger.preview.lora_block_scale import BlockScaleError

    ami = types.SimpleNamespace(load_file=lambda name: {UP_0: 1.0})
    original = ami.load_file

    with pytest.raises(BlockScaleError, match="read 0 times"):  # noqa: SIM117
        with generate._lora_blocks_scaled(ami, (scaling(),)):
            ami.load_file("other")
    assert ami.load_file is original


def test_a_scaled_lora_that_has_no_weights_in_the_blocks_stops_the_load() -> None:
    from anima_merger.preview.lora_block_scale import BlockScaleError

    ami = types.SimpleNamespace(load_file=lambda name: {UP_1: 1.0})

    with pytest.raises(BlockScaleError, match="no weights"):  # noqa: SIM117
        with generate._lora_blocks_scaled(ami, (scaling(),)):
            ami.load_file("scaled")


def test_the_options_of_the_script_say_there_is_no_block_scaling_by_default(tmp_path: Path) -> None:
    from tests.unit.test_runtime_scripts_generate_merge import options_for

    assert options_for(tmp_path).block_scalings == ()


def test_options_without_the_block_scalings_are_an_error_not_no_scaling() -> None:
    ami: Any = types.SimpleNamespace(load_file=lambda name: {})
    options: Any = types.SimpleNamespace(blocks=28, merge=None, dit="x")
    profile: Any = types.SimpleNamespace(blocks_to_swap=0)

    with pytest.raises(AttributeError, match="block_scalings"):
        generate.load_dit(ami, None, options, profile, torch.device("cpu"))


def test_the_error_of_a_lora_not_read_also_names_a_strength_of_zero() -> None:
    from anima_merger.preview.lora_block_scale import BlockScaleError

    ami = types.SimpleNamespace(load_file=lambda name: {})

    with pytest.raises(BlockScaleError, match="strength of 0"):  # noqa: SIM117
        with generate._lora_blocks_scaled(ami, (scaling(),)):
            pass


class _TinyDit:
    LATENT_CHANNELS = 2

    def __call__(self, x: torch.Tensor, *_: object, **__: object) -> torch.Tensor:
        return torch.zeros_like(x)


@pytest.mark.parametrize("sampler", ["er_sde", "euler"])
def test_the_noise_of_an_image_is_the_one_of_comfyui(
    sampler: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    starts: list[torch.Tensor] = []
    step_noise: list[tuple[int, float]] = []
    cpu = torch.device("cpu")

    def randn_tensor(
        shape: tuple[int, ...],
        *,
        generator: torch.Generator,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        starts.append(torch.randn(shape, generator=generator, device=device, dtype=dtype))
        return starts[-1]

    def er_sde(
        _denoise: object,
        x: torch.Tensor,
        _sigmas: object,
        generator: torch.Generator,
        *,
        flow_shift: float,
    ) -> torch.Tensor:
        step_noise.append((generator.initial_seed(), flow_shift))
        return x

    monkeypatch.setattr(generate, "er_sde", er_sde)
    options = Namespace(seed=5, steps=2, cfg=1.0, flow_shift=3.0, sampler=sampler)
    profile = Namespace(width=16, height=16)
    cond = torch.zeros(1)

    out = generate.sample(
        Namespace(randn_tensor=randn_tensor),
        _TinyDit(),
        options,
        profile,  # type: ignore[arg-type]
        (cond, cond),
        cpu,
    )

    expected = torch.randn(starts[0].shape, generator=torch.Generator().manual_seed(5))
    assert starts[0].dtype is torch.float32 and torch.equal(starts[0], expected)
    assert step_noise == ([(6, 3.0)] if sampler == "er_sde" else [])  # seed + 1: on the CPU
    assert out.dtype is torch.bfloat16
