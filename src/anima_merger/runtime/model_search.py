"""Looks for model files the user already has, so that they are linked and not downloaded again.

Only a few known folders are looked at (the app's own `models/`, and the model folders of Anima
LoRA Studio, of Krita AI Diffusion and of ComfyUI), each with its direct subfolders, and only
for the published file name with the right size. Nothing is read and nothing is linked here: a
candidate becomes a link only when the user says so and its SHA-256 is right.
"""

import os
from collections.abc import Mapping, Sequence
from itertools import islice
from pathlib import Path

from anima_merger.runtime.data_dir import default_data_dir
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.runtime.model_check import file_facts
from anima_merger.runtime.paths import RuntimePaths

_MAX_SUBFOLDERS = 256


def search_roots(
    paths: RuntimePaths, platform: str, env: Mapping[str, str], home: Path
) -> tuple[Path, ...]:
    """The folders where model files are likely to be, the app's own first."""
    share = default_data_dir(platform, env, home).parent
    return (
        paths.models_dir,
        share / "anima-trainer" / "models" / "anima",
        share / "krita" / "ai_diffusion" / "server" / "models",
        home / "ComfyUI" / "models",
    )


def _subfolders(root: Path) -> list[Path]:
    try:
        with os.scandir(root) as entries:
            folders = (Path(entry.path) for entry in entries if entry.is_dir())
            # Cut before sorting: a folder with millions of entries is not read whole.
            return sorted(islice(folders, _MAX_SUBFOLDERS))
    except OSError:
        return []


def real_path(path: Path) -> Path:
    """`path` with its links followed, or `path` itself when that cannot be read (a folder that
    went away, a loop): two paths are then compared as they are written."""
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return path


def find_candidates(model: CatalogModel, roots: Sequence[Path]) -> tuple[Path, ...]:
    """Files named like `model` and of its size in `roots` and their direct subfolders, each
    real file once, in the order found."""
    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        for folder in (root, *_subfolders(root)):
            path = folder / model.filename
            facts = file_facts(path)
            if facts is None or facts.size != model.size:
                continue
            real = real_path(path)
            if real not in seen:
                seen.add(real)
                found.append(path)
    return tuple(found)
