"""Load and validate the manifest data files (`manifests/anima_<old>_to_<new>.json`).

This module imports pydantic, so manifest.py imports it only when a manifest is first needed.
The files are read through importlib.resources, so they also work from an installed wheel.
"""

import json
from importlib import resources
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from anima_merger.core.arch.errors import InvalidManifest
from anima_merger.core.arch.manifest import BlockManifest

MANIFEST_PACKAGE = "anima_merger.core.arch"
_REINSTALL = "Reinstall the app: this data file is part of it and must not be edited"


class ManifestFile(BaseModel):
    """The content of one manifest file: nothing else is allowed."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=False)

    old_blocks: StrictInt  # the rules on the numbers are in manifest.validate_manifest
    new_blocks: StrictInt
    insertions: dict[int, StrictInt]  # new block -> source block, in the old numbering
    source: str = Field(min_length=1)  # where the numbers come from


def parse_manifest(data: Any, name: str) -> BlockManifest:
    """Validate the decoded JSON of a manifest file; InvalidManifest says what is wrong."""
    if not isinstance(data, dict):
        raise InvalidManifest(
            f"manifest file {name}: the content is not a JSON object. {_REINSTALL}"
        )
    try:
        parsed = ManifestFile.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'file'}: {err['msg']}"
            for err in exc.errors()
        )
        raise InvalidManifest(
            f"manifest file {name} is not valid ({problems}). {_REINSTALL}"
        ) from exc
    try:
        return BlockManifest.from_mapping(parsed.old_blocks, parsed.new_blocks, parsed.insertions)
    except InvalidManifest as exc:
        raise InvalidManifest(f"manifest file {name} is not valid ({exc}). {_REINSTALL}") from exc


def load_step(old_blocks: int, new_blocks: int) -> BlockManifest:
    """The manifest of the packaged file for one step between consecutive generations."""
    name = f"anima_{old_blocks}_to_{new_blocks}.json"
    try:
        text = resources.files(MANIFEST_PACKAGE).joinpath("manifests", name).read_text("utf-8")
        data = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InvalidManifest(f"manifest file {name} cannot be read ({exc}). {_REINSTALL}") from exc
    manifest = parse_manifest(data, name)
    if (manifest.old_blocks, manifest.new_blocks) != (old_blocks, new_blocks):
        raise InvalidManifest(
            f"manifest file {name} describes {manifest.old_blocks} to {manifest.new_blocks} "
            f"blocks, not {old_blocks} to {new_blocks}. {_REINSTALL}"
        )
    return manifest
