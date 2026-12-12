"""`scan_pictures`: find the pictures of the Library's LoRAs, after the files were scanned.

Three places, only read (nothing is written there, nothing is downloaded):
- each folder of the indexed files: a picture with the name of a LoRA file (`acl.png`,
  `acl.preview.png`; `.png`, `.jpg`, `.jpeg`, `.webp`, any case);
- the `sample` folder inside it, where kohya sd-scripts saves the samples of a training (and
  where users keep other images too): its PNG files;
- the folder of this app's images (and its folders, `MAX_DEPTH` levels down): its PNG files.

A PNG is kept when `picture_facts` knows it (a sample, or an image made with LoRAs by a known
generator). A picture whose size and modification time did not change keeps its facts without
being read. `cancel()` is asked before each picture: a cancelled search keeps the pictures the
index had. A picture whose path cannot be kept (control characters) is passed over.
"""

import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISREG
from typing import Final

from pydantic import ValidationError

from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.library.model import MAX_PICTURES, LibraryIndex, PictureFacts
from anima_merger.library.picture_facts import PICTURE_KEYS, beside_picture, picture_from_texts
from anima_merger.library.png_text import read_png_texts

MAX_DEPTH: Final = 4  # folders below the images folder that are searched
SAMPLE_FOLDER: Final = "sample"
PICTURE_SUFFIXES: Final = (".png", ".jpg", ".jpeg", ".webp")
_PREVIEW: Final = ".preview"
_PNG: Final = ".png"

ReadTextsFn = Callable[[Path], dict[str, str]]


@dataclass(frozen=True)
class PictureScan:
    index: LibraryIndex
    read: int  # pictures looked at again
    reused: int  # pictures unchanged since the last scan
    cancelled: bool


@dataclass(frozen=True)
class _Place:
    path: Path
    beside: bool  # beside a LoRA file (else a PNG to read)
    in_sample: bool = False


def _names(folder: Path) -> list[str]:
    try:
        return sorted(os.listdir(folder))
    except OSError:
        return []


def picture_stems(name: str) -> tuple[str, ...]:
    """The LoRA file stems a picture named `name` may show: `acl` for `acl.png`, `acl` and
    `acl.preview` for `acl.preview.PNG`; none for a name that is not a picture."""
    lower = name.lower()
    suffix = next((suffix for suffix in PICTURE_SUFFIXES if lower.endswith(suffix)), None)
    if suffix is None:
        return ()
    stem = name[: -len(suffix)]
    if stem.lower().endswith(_PREVIEW):
        return stem, stem[: -len(_PREVIEW)]
    return (stem,)


def _beside_and_samples(index: LibraryIndex) -> Iterator[_Place]:
    stems: dict[Path, set[str]] = {}
    for item in index.files:
        stems.setdefault(item.path.parent, set()).add(item.path.stem)
    for folder in sorted(stems):
        for name in _names(folder):
            if any(stem in stems[folder] for stem in picture_stems(name)):
                yield _Place(folder / name, beside=True)
        sample = folder / SAMPLE_FOLDER
        for name in _names(sample):
            if name.lower().endswith(_PNG):
                yield _Place(sample / name, beside=False, in_sample=True)


def _images(top: Path) -> Iterator[_Place]:
    for folder, subfolders, names in os.walk(top):
        depth = len(Path(folder).relative_to(top).parts)
        if depth >= MAX_DEPTH:
            subfolders.clear()
        subfolders.sort()
        for name in sorted(names):
            if name.lower().endswith(_PNG):
                yield _Place(Path(folder) / name, beside=False)


def _places(index: LibraryIndex, images_dir: Path | None) -> list[_Place]:
    found: dict[Path, _Place] = {}
    more = () if images_dir is None else _images(images_dir)
    for place in (*_beside_and_samples(index), *more):
        found.setdefault(place.path, place)
    return list(found.values())


def _facts(place: _Place, stat: os.stat_result, read_texts: ReadTextsFn) -> PictureFacts | None:
    """The facts at `place`; None when it is not kept."""
    try:
        if place.beside:
            return beside_picture(place.path, stat.st_size, stat.st_mtime_ns)
        return picture_from_texts(
            place.path,
            stat.st_size,
            stat.st_mtime_ns,
            read_texts(place.path),
            in_sample=place.in_sample,
        )
    except (OSError, ValidationError):  # gone meanwhile, or a name that cannot be kept
        return None


def _read_known(path: Path) -> dict[str, str]:
    """Only the texts `picture_facts` uses: the others are not kept even while reading."""
    return read_png_texts(path, PICTURE_KEYS)


def _current(
    place: _Place, old: PictureFacts | None, read_texts: ReadTextsFn
) -> tuple[PictureFacts | None, bool]:
    """The facts at `place` now (the old ones when the file did not change), and whether the
    file was looked at again."""
    try:
        stat = os.stat(place.path)
    except OSError:
        return None, False  # gone since it was listed
    if not S_ISREG(stat.st_mode):
        return None, False  # a folder, a pipe or a device with a picture's name: never opened
    same_role = old is not None and (old.kind == "beside") == place.beside
    if (
        same_role
        and old is not None
        and (stat.st_size, stat.st_mtime_ns) == (old.size, old.mtime_ns)
    ):
        return old, False
    return _facts(place, stat, read_texts), True


def scan_pictures(
    index: LibraryIndex,
    images_dir: Path | None,
    *,
    cancel: CancelFn | None = None,
    progress: ProgressFn | None = None,
    read_texts: ReadTextsFn | None = None,
) -> PictureScan:
    """The index with the pictures found now (see the module text)."""
    read_texts = read_texts or _read_known
    places = _places(index, images_dir)
    old = {item.path: item for item in index.pictures}
    kept: list[PictureFacts] = []
    read = reused = 0
    for done, place in enumerate(places, start=1):
        if cancel is not None and cancel():
            return PictureScan(index, read, reused, cancelled=True)
        picture, was_read = _current(place, old.get(place.path), read_texts)
        read += was_read
        reused += picture is not None and not was_read
        if picture is not None:
            kept.append(picture)
        if progress is not None:
            progress(done, len(places))
    pictures = tuple(kept[:MAX_PICTURES])
    return PictureScan(index.model_copy(update={"pictures": pictures}), read, reused, False)
