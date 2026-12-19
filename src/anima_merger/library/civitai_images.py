"""The images of Civitai the Library shows (M5r6): which are wanted, and where they are saved.

Of the images of the answer that found a file (civitai.com first), the first `IMAGES_PER_FILE`
whose level is known and within the limit of the settings are wanted. They are saved in the data
folder, in `library/civitai-images/<sha256>/`, never beside the models, as
`<site>-<position in the answer>-<mark>.<kind>`: the name is made by the app, never taken from
the address; the position gives back the level of a saved image, and the mark (the start of the
SHA-256 of its address) tells another image at the same place, so a picture is never shown under
the level of another one. The kind is read from the
content (PNG, JPEG or WebP), not from the address. Downloading and deleting are in
`library.civitai_images_fetch`.
"""

import hashlib
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.library.civitai_lookup import civitai_of
from anima_merger.library.model import CivitaiFacts, CivitaiImage, LibraryIndex
from anima_merger.runtime.settings import IMAGE_LEVELS

IMAGES_PER_FILE: Final = 4
MAX_IMAGE_BYTES: Final = 10 * 1024 * 1024
SIZED_WIDTH: Final = 1024  # a smaller copy is asked from the image server (to be checked)
IMAGE_KINDS: Final = ("png", "jpeg", "webp")
LEVEL_NAMES: Final = {level: name for name, level in IMAGE_LEVELS.items()}  # 2: "PG-13"
_IMAGE_HOST: Final = "image.civitai.com"
_SIZE_PART = re.compile(r"width=(\d{1,6})|original=true")
# Two digits for the place of the image: enough for MAX_CIVITAI_IMAGES (20); widen them
# together (a test checks it).
_NAME = re.compile(r"(com|red)-(\d{1,2})-([0-9a-f]{8})\.(png|jpeg|webp)")
_MARK_CHARS: Final = 8


@dataclass(frozen=True)
class SavedImage:
    path: Path
    level: int
    site: str


def images_dir_of(root: Path, sha256: str) -> Path:
    """The folder of the images of the file with this SHA-256 (`root`: `RuntimePaths`
    `civitai_images_dir`). The SHA-256 is checked by the index: 64 hexadecimal digits."""
    return root / sha256


def url_mark(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:_MARK_CHARS]


def image_name(site: str, position: int, image: CivitaiImage, kind: str) -> str:
    return f"{site}-{position}-{url_mark(image.url)}.{kind}"


def parse_image_name(name: str) -> tuple[str, int, str] | None:
    """The site, the position and the mark of a file named by the app; None for any other."""
    match = _NAME.fullmatch(name)
    return None if match is None else (match[1], int(match[2]), match[3])


def found_answer(index: LibraryIndex, sha256: str) -> CivitaiFacts | None:
    """The answer that found the file with this SHA-256, civitai.com first."""
    return next((item for item in civitai_of(index, sha256) if item.found), None)


def wanted_images(answer: CivitaiFacts, limit: int) -> tuple[tuple[int, CivitaiImage], ...]:
    """The images of `answer` to show: the first ones with a known level up to `limit`."""
    wanted = (
        (position, image)
        for position, image in enumerate(answer.images)
        if image.level is not None and image.level <= limit
    )
    return tuple(wanted)[:IMAGES_PER_FILE]


def sized_url(image: CivitaiImage) -> str:
    """The address of a copy at most `SIZED_WIDTH` wide, when the image server of Civitai gives
    the size in the address (`/width=450/`, `/original=true/`); else the address as it is."""
    parts = urllib.parse.urlsplit(image.url)
    if parts.hostname != _IMAGE_HOST or (image.width is not None and image.width <= SIZED_WIDTH):
        return image.url
    sized = [_sized(segment) for segment in parts.path.split("/")]
    return urllib.parse.urlunsplit(parts._replace(path="/".join(sized)))


def _sized(segment: str) -> str:
    """`segment` asking at most `SIZED_WIDTH`; a smaller width asked is kept (never larger)."""
    match = _SIZE_PART.fullmatch(segment)
    if match is None:
        return segment
    if match[1] is not None and int(match[1]) <= SIZED_WIDTH:
        return segment
    return f"width={SIZED_WIDTH}"


def image_kind(data: bytes) -> str | None:
    """`png`, `jpeg` or `webp` from the first bytes; None for anything else."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def saved_path(folder: Path, site: str, position: int, image: CivitaiImage) -> Path | None:
    """The saved copy of `image` at this position, whatever its kind; None when there is none."""
    for kind in IMAGE_KINDS:
        path = folder / image_name(site, position, image, kind)
        if path.is_file() and not path.is_symlink():
            return path
    return None


def saved_images(
    root: Path, index: LibraryIndex, sha256: str | None, limit: int
) -> tuple[SavedImage, ...]:
    """The images saved for the file with this SHA-256 that are wanted now, in order."""
    answer = None if sha256 is None else found_answer(index, sha256)
    if answer is None or sha256 is None:
        return ()
    folder = images_dir_of(root, sha256)
    found = (
        (saved_path(folder, answer.site, position, image), image)
        for position, image in wanted_images(answer, limit)
    )
    return tuple(
        SavedImage(path, image.level, answer.site)
        for path, image in found
        if path is not None and image.level is not None
    )
