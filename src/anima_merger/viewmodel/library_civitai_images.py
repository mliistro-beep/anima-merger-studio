"""The choices about the images of Civitai in Settings (M5r6, no Qt).

`save_civitai_images` saves a choice at once, like the sites, and says whether the limit went
down. Then `prune_civitai_images` (off the window's thread: it reads the index) deletes the
images above it (`library.civitai_images_fetch.prune_images`). It only reads the index, so it
takes no lock: the index is replaced by a rename, and a download still writing is left alone.
Images are downloaded only by a search.
"""

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from anima_merger.library.civitai_images_fetch import PruneOutcome, prune_images
from anima_merger.library.index_file import index_path_for, load_index
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import (
    IMAGE_LEVELS,
    ImageLimit,
    Settings,
    load_settings,
    save_settings,
    with_civitai_images,
)


@dataclass(frozen=True)
class ImagesChoice:
    settings: Settings
    lowered: bool = False  # the limit went down: the images above it are to delete


def save_civitai_images(
    settings_path: Path,
    *,
    on: bool | None = None,
    limit: ImageLimit | None = None,
    adult: bool | None = None,
) -> ImagesChoice:
    """Save the choices given (`SettingsError` when an adult limit is locked)."""
    before = load_settings(settings_path)
    settings = with_civitai_images(before, on=on, limit=limit, adult=adult)
    save_settings(settings_path, settings)
    lowered = IMAGE_LEVELS[settings.civitai_image_limit] < IMAGE_LEVELS[before.civitai_image_limit]
    return ImagesChoice(settings, lowered)


def prune_civitai_images(
    settings: Settings,
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> PruneOutcome:
    """Delete the images of Civitai above the limit of `settings`."""
    path = index_path_for(
        settings, sys.platform, os.environ if environ is None else environ, home or Path.home()
    )
    root = RuntimePaths(path.parent).civitai_images_dir
    return prune_images(load_index(path), root, IMAGE_LEVELS[settings.civitai_image_limit])
