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
from anima_merger.preview.block_ranges import runs_text, value_text
from anima_merger.preview.noise_version import NOISE_VERSION
from anima_merger.preview.request import GenerationRequest, LoraUse, MergeUse

APP_NAME = "Anima Merger Studio"
PARAMETERS_KEY = "parameters"
SETTINGS_KEY = "anima_merger_studio"


@dataclass(frozen=True)
class ImageMetadata:
    parameters: str
    settings: str  # JSON: generator, version, noise, request, and sha256 when known


def merge_label(use: MergeUse) -> str:
    """What the Model field says for a temporary merge: the sources by file name, no folder."""
    return "temporary merge of " + " + ".join(escape_surrogates(path.stem) for path in use.sources)


def _model_text(request: GenerationRequest) -> str:
    if request.merge is not None:
        return merge_label(request.merge)
    return escape_surrogates(request.checkpoint.stem)


def _parameters_name(stem: str) -> str:
    """`stem` for the `parameters` line, where ", " separates the fields: commas and line breaks
    become spaces."""
    return " ".join(escape_surrogates(stem).replace(",", " ").split())


def _block_scale_text(request: GenerationRequest) -> str:
    """`LoRA block scale: NAME blocks 0-2,5 xV, ` for each LoRA that has one (else nothing)."""
    return "".join(
        f"LoRA block scale: {_parameters_name(lora.path.stem)} blocks "
        f"{runs_text(lora.block_scale.blocks)} x{value_text(lora.block_scale.value)}, "
        for lora in request.loras
        if lora.block_scale is not None
    )


def _lora_entry(lora: LoraUse) -> dict[str, object]:
    entry: dict[str, object] = {
        "file": escape_surrogates(lora.path.name),
        "strength": lora.strength,
    }
    if lora.block_scale is not None:
        entry["block_scale"] = lora.block_scale.model_dump(mode="json")
    return entry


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
        f"Model: {_model_text(request)}, Flow shift: {request.flow_shift}, "
        f"{_block_scale_text(request)}"
        f"Version: {APP_NAME} {version}"
    )
    return "\n".join(lines)


def _source_entries(use: MergeUse, hashes: Mapping[str, str] | None) -> list[dict[str, str]]:
    """The sources by file name with their SHA-256 when known. `hashes` keys a file name that
    two files share as `name`, `name (2)`, ... in the order of the files (`cli_generate_hashes`):
    each source takes the first of those keys that no earlier source took."""
    claimed: set[str] = set()
    entries = []
    for path in use.sources:
        name = escape_surrogates(path.name)
        entry = {"file": name}
        keys = [name] + [f"{name} ({number})" for number in range(2, len(use.sources) + 2)]
        found = [key for key in keys if hashes and key in hashes]
        key = next((key for key in found if key not in claimed), found[0] if found else None)
        if key is not None and hashes:
            claimed.add(key)
            entry["sha256"] = hashes[key]
        entries.append(entry)
    return entries


def _merge_entry(use: MergeUse, hashes: Mapping[str, str] | None) -> dict[str, object]:
    return {
        "sources": _source_entries(use, hashes),
        **use.model_dump(mode="json", exclude={"sources"}),
    }


def _settings(request: GenerationRequest, version: str, hashes: Mapping[str, str] | None) -> str:
    values = request.model_dump(mode="json", exclude={"checkpoint", "loras", "merge"})
    entry: dict[str, object] = {
        "checkpoint": (
            _model_text(request)
            if request.merge is not None
            else escape_surrogates(request.checkpoint.name)
        ),
        "blocks": values.pop("blocks"),
        "loras": [_lora_entry(lora) for lora in request.loras],
        **values,
    }
    if request.merge is not None:
        entry["merge"] = _merge_entry(request.merge, hashes)
    settings: dict[str, object] = {
        "generator": APP_NAME,
        "version": version,
        "noise": NOISE_VERSION,
        "request": entry,
    }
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
