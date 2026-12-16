"""The images of Civitai in the terminal (M5r6): the downloads of `library civitai`, the lines
of `library show` and of `library civitai-images`. What is wanted and where it is saved:
`library.civitai_images`; downloading and deleting: `library.civitai_images_fetch`."""

import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Final

from anima_merger.cli import clear_progress, progress_for
from anima_merger.cli_format import safe_text
from anima_merger.library.civitai_client import fetch_bytes
from anima_merger.library.civitai_images import MAX_IMAGE_BYTES, saved_images
from anima_merger.library.civitai_images_fetch import ImagesOutcome, fetch_images, prune_images
from anima_merger.library.model import LibraryIndex
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import IMAGE_LEVELS, Settings

IMAGE_PAUSE_SECONDS: Final = 0.5  # between two images: the image server of Civitai
_LIMIT_OF: Final = {level: name for name, level in IMAGE_LEVELS.items()}
_ADULT_NOTE: Final = (
    "adult levels: unlocked (R, X and XXX show adult content: adults only; the level is the "
    "one Civitai gives each image)"
)


def _fetch_image(url: str) -> bytes | None:
    return fetch_bytes(url, max_bytes=MAX_IMAGE_BYTES)


def _pause() -> None:
    time.sleep(IMAGE_PAUSE_SECONDS)


def images_root(index_path: Path) -> Path:
    """Where the images of Civitai are, for the Library file `index_path`."""
    return RuntimePaths(index_path.parent).civitai_images_dir


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def prune(index: LibraryIndex, index_path: Path, settings: Settings) -> list[str]:
    """Delete the images no longer wanted; a line when some went, or could not."""
    try:
        outcome = prune_images(
            index, images_root(index_path), IMAGE_LEVELS[settings.civitai_image_limit]
        )
    except OSError as exc:
        return [_not_deleted(exc.strerror or str(exc))]
    lines = [f"Civitai images: {_plural(outcome.removed, 'image')} deleted."]
    if outcome.failed:
        lines.append(_not_deleted(_plural(outcome.failed, "file")))
    return lines if outcome.removed or outcome.failed else []


def _not_deleted(what: str) -> str:
    return (
        f"Civitai images: some could not be deleted ({safe_text(what)}). Check the permissions "
        "of the data folder"
    )


def _outcome_lines(outcome: ImagesOutcome) -> list[str]:
    lines = [f"Civitai images: {outcome.saved} downloaded."]
    lines += [f"  Not kept: {safe_text(problem)}" for problem in outcome.problems]
    if outcome.stopped:
        lines.append(
            "The images stopped at the first failed request; those saved are kept. The next "
            "search downloads only what is missing"
        )
    if outcome.cancelled:
        lines.append("Stopped: the images saved are kept; the next search goes on.")
    return lines


def download(
    index: LibraryIndex,
    index_path: Path,
    settings: Settings,
    shas: Iterable[str],
    stop: Callable[[], bool],
) -> list[str]:
    """Download the wanted images of these files (the caller prunes, holding the index)."""
    try:
        outcome = fetch_images(
            index,
            shas,
            images_root(index_path),
            IMAGE_LEVELS[settings.civitai_image_limit],
            fetch=_fetch_image,
            cancel=stop,
            progress=progress_for(sys.stderr, "Downloading Civitai images"),
            pause=_pause,
        )
    finally:
        clear_progress(sys.stderr)
    return _outcome_lines(outcome)


def show_lines(
    index: LibraryIndex, index_path: Path, settings: Settings, sha256: str | None
) -> list[str]:
    """The images of Civitai saved for one file, for `library show`."""
    found = saved_images(
        images_root(index_path), index, sha256, IMAGE_LEVELS[settings.civitai_image_limit]
    )
    return [
        f"  Civitai image ({_LIMIT_OF[image.level]}): {safe_text(str(image.path))}"
        for image in found
    ]


def state_lines(settings: Settings) -> list[str]:
    """The choices of `library civitai-images`."""
    if not settings.civitai_images:
        return ["Civitai images: off. 'library civitai' downloads no image."]
    note = _ADULT_NOTE if settings.civitai_adult else "adult levels: locked"
    return [f"Civitai images: on, up to {settings.civitai_image_limit} ({note})."]
