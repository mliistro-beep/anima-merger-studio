"""The texts saved in every generated PNG: `parameters` in the A1111 / Forge layout (read by
Civitai and image viewers) and a JSON of the request, so the image can be made again later.

Only file names are saved, never folders: an image shared online must not show where the user
keeps their files. The hashes of the files, when known, tell which files they were.

Ported from Anima LoRA Studio (preview/image_metadata.py, runtime_scripts/png_text.py).
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass

from anima_merger.core.escape import escape_surrogates
from anima_merger.preview.request import GenerationRequest

APP_NAME = "Anima Merger Studio"
PARAMETERS_KEY = "parameters"
SETTINGS_KEY = "anima_merger_studio"


@dataclass(frozen=True)
class ImageMetadata:
    parameters: str
    settings: str  # JSON: generator, version, request, and sha256 when known


def _parameters(request: GenerationRequest, version: str) -> str:
    tags = "".join(
        f" <lora:{escape_surrogates(lora.path.stem)}:{lora.strength}>" for lora in request.loras
    )
    lines = [f"{request.prompt}{tags}"]
    if request.negative_prompt:
        lines.append(f"Negative prompt: {request.negative_prompt}")
    lines.append(
        f"Steps: {request.steps}, Sampler: {request.sampler}, CFG scale: {request.cfg}, "
        f"Seed: {request.seed}, Size: {request.width}x{request.height}, "
        f"Model: {escape_surrogates(request.checkpoint.stem)}, Flow shift: {request.flow_shift}, "
        f"Version: {APP_NAME} {version}"
    )
    return "\n".join(lines)


def _settings(request: GenerationRequest, version: str, hashes: Mapping[str, str] | None) -> str:
    values = request.model_dump(mode="json", exclude={"checkpoint", "loras"})
    entry = {
        "checkpoint": escape_surrogates(request.checkpoint.name),
        "blocks": values.pop("blocks"),
        "loras": [
            {"file": escape_surrogates(lora.path.name), "strength": lora.strength}
            for lora in request.loras
        ],
        **values,
    }
    settings: dict[str, object] = {"generator": APP_NAME, "version": version, "request": entry}
    if hashes:
        settings["sha256"] = {escape_surrogates(name): digest for name, digest in hashes.items()}
    return json.dumps(settings)


def image_metadata(
    request: GenerationRequest, version: str, hashes: Mapping[str, str] | None = None
) -> ImageMetadata:
    """The metadata of the image of `request`; `hashes` maps file names to their SHA-256."""
    return ImageMetadata(_parameters(request, version), _settings(request, version, hashes))


def png_texts(parameters: str, settings: str) -> dict[str, str]:
    """The text chunks to write, by key; empty texts are left out."""
    texts = {PARAMETERS_KEY: parameters, SETTINGS_KEY: settings}
    return {key: text for key, text in texts.items() if text}
