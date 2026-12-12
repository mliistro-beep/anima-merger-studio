"""The command that runs the generation script in the runtime venv."""

import json
from pathlib import Path

from anima_merger.preview.command import generation_launch
from anima_merger.preview.image_metadata import ImageMetadata
from anima_merger.preview.request import GenerationRequest, LoraUse
from anima_merger.preview.vram_profile import PROFILES
from anima_merger.runtime.paths import RuntimePaths

PATHS = RuntimePaths(Path("/data"), "linux")
ENCODER = Path("/models/qwen.safetensors")
VAE = Path("/models/vae.safetensors")
OUTPUT = Path("/data/generated/image.png")
REQUEST = GenerationRequest(
    checkpoint=Path("/models/anima.safetensors"), blocks=40, prompt="--a cat", seed=7
)


def value_after(arguments: tuple[str, ...], option: str) -> str:
    return arguments[arguments.index(option) + 1]


def test_the_script_runs_as_a_module_of_the_venv_python_in_isolated_mode() -> None:
    launch = generation_launch(PATHS, REQUEST, text_encoder=ENCODER, vae=VAE, output=OUTPUT)

    assert launch.program == Path("/data/venv/bin/python")
    assert launch.arguments[:5] == (
        "-I",
        "-u",
        "-B",
        "-m",
        "anima_merger.runtime_scripts.generate",
    )
    assert launch.working_dir == Path("/data")


def test_every_value_of_the_request_is_passed() -> None:
    launch = generation_launch(PATHS, REQUEST, text_encoder=ENCODER, vae=VAE, output=OUTPUT)
    arguments = launch.arguments

    expected = {
        "--sd_scripts": "/data/sd-scripts",
        "--dit": "/models/anima.safetensors",
        "--blocks": "40",
        "--qwen3": "/models/qwen.safetensors",
        "--vae": "/models/vae.safetensors",
        "--steps": "30",
        "--cfg": "6.5",
        "--flow_shift": "3.0",
        "--seed": "7",
        "--sampler": "er_sde",
        "--margin_mib": "512",
        "--ram_margin_mib": "1024",
        "--output": "/data/generated/image.png",
    }
    assert {option: value_after(arguments, option) for option in expected} == expected
    assert "--lora" not in arguments
    assert not any(argument.startswith("--png_") for argument in arguments)


def test_a_prompt_that_starts_with_a_dash_cannot_be_read_as_an_option() -> None:
    launch = generation_launch(PATHS, REQUEST, text_encoder=ENCODER, vae=VAE, output=OUTPUT)

    assert "--prompt=--a cat" in launch.arguments
    assert "--negative_prompt=" in launch.arguments


def test_each_lora_is_passed_with_its_strength_in_order() -> None:
    loras = (
        LoraUse(path=Path("/loras/a.safetensors"), strength=0.5),
        LoraUse(path=Path("/loras/b.safetensors"), strength=-1.0),
    )
    request = REQUEST.model_copy(update={"loras": loras})

    arguments = generation_launch(
        PATHS, request, text_encoder=ENCODER, vae=VAE, output=OUTPUT
    ).arguments

    start = arguments.index("--lora")
    assert arguments[start : start + 8] == (
        "--lora",
        "/loras/a.safetensors",
        "--lora_multiplier",
        "0.5",
        "--lora",
        "/loras/b.safetensors",
        "--lora_multiplier",
        "-1.0",
    )


def test_the_profiles_are_given_with_their_estimates_for_this_image_and_this_model() -> None:
    launch = generation_launch(PATHS, REQUEST, text_encoder=ENCODER, vae=VAE, output=OUTPUT)

    profiles = json.loads(value_after(launch.arguments, "--profiles"))

    assert [profile["name"] for profile in profiles] == ["standard", "block_swap", "low_vram"]
    assert profiles[0] == {
        "name": "standard",
        "vae_tiling": False,
        "blocks_to_swap": 0,
        "text_encoder_cpu": False,
        "width": 1024,
        "height": 1024,
        "estimate_mib": 6366,
        "ram_mib": 4150,
        "cpu_ram_mib": 5886,
    }
    assert profiles[1]["blocks_to_swap"] == 38


def test_a_profile_that_would_not_save_memory_is_not_passed() -> None:
    launch = generation_launch(
        PATHS,
        REQUEST,
        text_encoder=ENCODER,
        vae=VAE,
        output=OUTPUT,
        profiles=(PROFILES[0], PROFILES[0]),
    )

    assert len(json.loads(value_after(launch.arguments, "--profiles"))) == 1


def test_the_texts_of_the_png_are_passed_so_that_a_dash_is_not_an_option() -> None:
    metadata = ImageMetadata("-a line", '{"a": 1}')

    arguments = generation_launch(
        PATHS, REQUEST, text_encoder=ENCODER, vae=VAE, output=OUTPUT, metadata=metadata
    ).arguments

    assert "--png_parameters=-a line" in arguments
    assert '--png_settings={"a": 1}' in arguments


def test_the_environment_adds_only_what_the_script_needs() -> None:
    plain = generation_launch(PATHS, REQUEST, text_encoder=ENCODER, vae=VAE, output=OUTPUT)
    chosen = generation_launch(
        PATHS, REQUEST, text_encoder=ENCODER, vae=VAE, output=OUTPUT, gpu_index=1
    )

    assert dict(plain.env) == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    assert dict(chosen.env) == {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_VISIBLE_DEVICES": "1",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",  # numbered as nvidia-smi numbers the cards
    }
