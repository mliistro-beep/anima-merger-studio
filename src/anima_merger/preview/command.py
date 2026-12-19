"""The command that makes one image: the generation script run by the Python of the runtime
venv, as a list of arguments (never a shell).

The script tries the memory profiles in order, from the first that fits the free GPU memory
with the margin, skipping those that do not fit the available system RAM; fallbacks that would
not save GPU memory for this image and this model are left out here.

Ported from Anima LoRA Studio (preview/inference_command.py).
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from anima_merger.preview.image_metadata import ImageMetadata
from anima_merger.preview.request import GenerationRequest
from anima_merger.preview.vram_profile import (
    MARGIN_MIB,
    PROFILES,
    RAM_MARGIN_MIB,
    GenerationProfile,
    blocks_to_swap,
    estimate_mib,
    fallback_chain,
    ram_mib,
)
from anima_merger.runtime.paths import RuntimePaths

SCRIPT_MODULE = "anima_merger.runtime_scripts.generate"
# -I: no PYTHON* variables, no user site, no current folder on the path; -u: lines arrive as
# they are printed; -B: no __pycache__ written in sd-scripts
PYTHON_OPTIONS = ("-I", "-u", "-B")


@dataclass(frozen=True)
class Launch:
    """A process to start: `env` holds only the variables to add to those of the app."""

    program: Path
    arguments: tuple[str, ...]
    env: Mapping[str, str]
    working_dir: Path


def profiles_json(
    request: GenerationRequest, profiles: tuple[GenerationProfile, ...], extra_ram_mib: int = 0
) -> str:
    """The `--profiles` argument for `request`; `extra_ram_mib` is RAM the run needs besides the
    models (the latents a grid keeps). The RAM is given with and without a GPU: the script is the
    one that finds out whether CUDA can be used."""
    size = (request.width, request.height)
    merging = request.merge is not None
    entries = [
        {
            "name": profile.name,
            "vae_tiling": profile.vae_tiling,
            "blocks_to_swap": blocks_to_swap(profile, request.blocks),
            "text_encoder_cpu": profile.text_encoder_cpu,
            "width": request.width,
            "height": request.height,
            "estimate_mib": estimate_mib(profile, *size, request.blocks),
            "ram_mib": ram_mib(profile, request.blocks, merging=merging) + extra_ram_mib,
            "cpu_ram_mib": ram_mib(profile, request.blocks, merging=merging, gpu=False)
            + extra_ram_mib,
        }
        for profile in fallback_chain(profiles, *size, request.blocks)
    ]
    return json.dumps(entries)


def script_environment(gpu_index: int | None) -> Mapping[str, str]:
    """The variables to add for the script: less memory held between the phases, and the card."""
    env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
        # CUDA numbers the cards fastest-first by default; nvidia-smi (where gpu_index comes
        # from) numbers them by bus position
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return MappingProxyType(env)


def _png_text_arguments(metadata: ImageMetadata | None) -> tuple[str, ...]:
    """With `=`: a text starting with a dash must not be read as an option."""
    if metadata is None:
        return ()
    return (f"--png_parameters={metadata.parameters}", f"--png_settings={metadata.settings}")


def generation_launch(
    paths: RuntimePaths,
    request: GenerationRequest,
    *,
    text_encoder: Path,
    vae: Path,
    output: Path,
    metadata: ImageMetadata | None = None,
    gpu_index: int | None = None,
    merge_job: Path | None = None,
    profiles: tuple[GenerationProfile, ...] = PROFILES,
) -> Launch:
    """The process that generates the image of `request` into `output` (a PNG file). With
    `merge_job` (the file that holds the merge, `preview/merge_job.py`) the DiT is merged from
    the sources while it loads."""
    loras = tuple(
        part
        for lora in request.loras
        for part in ("--lora", str(lora.path), "--lora_multiplier", str(lora.strength))
    )
    arguments = (
        *PYTHON_OPTIONS,
        "-m", SCRIPT_MODULE,
        "--sd_scripts", str(paths.sd_scripts_dir),
        "--dit", str(request.checkpoint),
        "--blocks", str(request.blocks),
        "--qwen3", str(text_encoder),
        "--vae", str(vae),
        *loras,
        # One item each: as two, argparse takes a prompt starting with "-" for an option.
        f"--prompt={request.prompt}",
        f"--negative_prompt={request.negative_prompt}",
        "--steps", str(request.steps),
        "--cfg", str(request.cfg),
        "--flow_shift", str(request.flow_shift),
        "--seed", str(request.seed),
        "--sampler", request.sampler,
        "--profiles", profiles_json(request, profiles),
        "--margin_mib", str(MARGIN_MIB),
        "--ram_margin_mib", str(RAM_MARGIN_MIB),
        "--output", str(output),
        *_png_text_arguments(metadata),
        *(() if merge_job is None else ("--merge_job", str(merge_job))),
    )  # fmt: skip
    return Launch(paths.venv_python, arguments, script_environment(gpu_index), paths.root)
