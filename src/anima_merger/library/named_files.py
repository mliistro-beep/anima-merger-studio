"""Finding on disk a model or LoRA that a picture or a recipe names (no Qt).

A picture or a recipe keeps file names, never folders, and sometimes the SHA-256 (this app) or
its first 10 hex digits (A1111's short hash). The files the app knows (`KnownFile`: those of the
Library index, with their SHA-256 when some step hashed them) are looked through first:
a matching hash is certain, whatever the name; a file with the name and a different known hash is
never taken. Then the name alone, in the known files and then in the folders given (the folder of
the file read, the folders the page uses): probable, since another file may have that name.
Nothing is hashed here, so it is quick; it only looks at which files are there (off the window).
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from anima_merger.library.model import LibraryIndex
from anima_merger.preview.png_settings_model import NamedFile

type Reliability = Literal["certo", "probabile"]


@dataclass(frozen=True)
class KnownFile:
    path: Path
    sha256: str | None


@dataclass(frozen=True)
class Found:
    """The file found, how sure it is, and its SHA-256 when a known hash matched (certo)."""

    path: Path
    reliability: Reliability
    sha256: str | None = None


def known_files(index: LibraryIndex) -> tuple[KnownFile, ...]:
    """The files of the Library index, with their SHA-256 when known."""
    return tuple(KnownFile(facts.path, facts.sha256) for facts in index.files)


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _hash_matches(wanted: NamedFile, digest: str | None) -> bool:
    if digest is None:
        return False
    if wanted.sha256 is not None:
        return digest == wanted.sha256
    return wanted.short_hash is not None and digest.startswith(wanted.short_hash)


def _hash_differs(wanted: NamedFile, digest: str | None) -> bool:
    """Both hashes are known and they are not the same file."""
    has_hash = wanted.sha256 is not None or wanted.short_hash is not None
    return has_hash and digest is not None and not _hash_matches(wanted, digest)


def _by_name(wanted: NamedFile, known: Iterable[KnownFile], folders: Iterable[Path]) -> Path | None:
    for file in known:
        same = file.path.name == wanted.name and not _hash_differs(wanted, file.sha256)
        if same and _is_file(file.path):
            return file.path
    for folder in folders:
        candidate = folder / wanted.name
        if _is_file(candidate):
            return candidate
    return None


def find_named(
    wanted: NamedFile, known: Sequence[KnownFile], folders: Sequence[Path]
) -> Found | None:
    """The file on disk that `wanted` names, how sure it is, or None when none is found."""
    for file in known:
        if _hash_matches(wanted, file.sha256) and _is_file(file.path):
            return Found(file.path, "certo", file.sha256)
    path = _by_name(wanted, known, folders)
    return None if path is None else Found(path, "probabile")
