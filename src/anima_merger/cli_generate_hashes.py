"""The SHA-256 of the checkpoint (the sources of a temporary merge) and the LoRAs of an image, for
its metadata.

The metadata names files, not folders, so the hashes are by file name. Two files with the same
name and different content (LoRAs from two folders) would share a key: the second one gets
` (2)`, `(3)`, ... added, so no hash is attributed to the wrong file.
"""

import sys
from collections.abc import Mapping
from pathlib import Path

from anima_merger.cli import clear_progress
from anima_merger.cli_run import byte_progress
from anima_merger.core.hashing import hash_files
from anima_merger.preview.request import GenerationRequest


def request_paths(request: GenerationRequest) -> list[Path]:
    """The files whose hash the image of `request` names: the model files, then the LoRAs."""
    seen: dict[Path, None] = {}
    for path in (*request.model_files, *(lora.path for lora in request.loras)):
        seen.setdefault(path)
    return list(seen)


def _key(name: str, taken: dict[str, str], digest: str) -> str:
    """`name`, or `name (N)` when the name is used by a file with another hash."""
    key, number = name, 1
    while key in taken and taken[key] != digest:
        number += 1
        key = f"{name} ({number})"
    return key


def hash_paths(paths: list[Path]) -> dict[Path, str]:
    """Path -> SHA-256 of each file, with the byte progress on a terminal; Ctrl+C stops it.
    HashError, FileChanged or OSError when a file cannot be read."""
    sizes = {path: path.stat().st_size for path in paths}
    try:
        return dict(
            hash_files(
                paths,
                byte_progress=byte_progress(sys.stderr, "Hashing"),
                expected_sizes=sizes,
            )
        )
    finally:
        clear_progress(sys.stderr)


def named_hashes(paths: list[Path], digests: Mapping[Path, str]) -> dict[str, str]:
    """File name -> SHA-256 of `paths`; a name two files share is told apart (see `_key`)."""
    named: dict[str, str] = {}
    for path in paths:
        named[_key(path.name, named, digests[path])] = digests[path]
    return named


def file_hashes(request: GenerationRequest) -> dict[str, str]:
    """File name -> SHA-256 of the checkpoint and the LoRAs of `request`."""
    paths = request_paths(request)
    return named_hashes(paths, hash_paths(paths))
