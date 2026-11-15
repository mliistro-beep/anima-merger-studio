"""Where the image of `generate` is written, and the cleanup of what the script leaves.

With `--out` the file is checked like the destinations of the other commands (a new file with the
right suffix in an existing, writable folder), and an unfinished `NAME.png.partial` beside it
refuses the name too: the script writes the image to that file first, and the app removes it when
a run does not finish, so it must be sure the file is its own. Without `--out` the image goes in
the folder of the images of the settings, else in the `generated` folder of the data folder, with a
name made of the model, the seed and the time (`preview/output_name.py`).
"""

import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from anima_merger.core.atomic_file import check_destination, check_folder_writable
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message
from anima_merger.preview.output_name import IMAGE_SUFFIX, free_image_path, image_file_name
from anima_merger.preview.script_run import partial_path
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import Settings

Clock = Callable[[], datetime]


def _given_output(out: Path) -> Path:
    destination = check_destination(out, overwrite=False, suffix=IMAGE_SUFFIX)
    check_folder_writable(destination)
    if os.path.lexists(partial_path(destination)):
        raise AnimaMergerError(
            message(
                partial_path(destination),
                "an unfinished image of an earlier run is here",
                "Delete it if no other run is writing to this folder, or choose another name",
            )
        )
    return destination


def _folder_of_images(settings: Settings, paths: RuntimePaths) -> Path:
    folder = settings.images_dir if settings.images_dir is not None else paths.generated_dir
    if os.path.lexists(folder) and not folder.is_dir():
        raise AnimaMergerError(
            message(
                folder,
                "the folder for the images is not a folder",
                "Choose another one in the settings file ('images_dir'), or use --out",
            )
        )
    if folder.is_dir():
        check_folder_writable(folder / "image")
    return folder


def resolve_output(  # noqa: PLR0913 - what names the image: the choices and the clock
    out: Path | None,
    settings: Settings,
    paths: RuntimePaths,
    model_stem: str,
    seed: int,
    clock: Clock,
) -> Path:
    """The path of the image to write; AnimaMergerError (SafeWriteError included) when no image
    can be written there."""
    if out is not None:
        return _given_output(Path(os.path.abspath(out)))
    name = image_file_name(model_stem, seed, clock())
    return free_image_path(_folder_of_images(settings, paths), name)


def remove_unfinished(output: Path, *, created: bool, kept: bool) -> Path | None:
    """Remove the `.partial` file this run's script created (`created`), unless it holds a
    finished image that could not take its name (`kept`). A file the script did not say it
    created is never touched: it may be another run's. The path when it could not be removed
    (the caller says so), else None."""
    partial = partial_path(output)
    if not created or kept or not os.path.lexists(partial):
        return None
    try:
        partial.unlink()
    except OSError:
        return partial
    return None


def written(output: Path) -> bool:
    """True when something has the name of the image."""
    return os.path.lexists(output)


def published(output: Path, *, saved: bool, created: bool) -> bool:
    """True when the image at `output` is this run's: the script said it saved it, or it
    created the partial file and that file (or its renamed self) is what has the name now."""
    if saved:
        return os.path.lexists(output)
    if not created or not os.path.lexists(output):
        return False
    partial = partial_path(output)
    if not os.path.lexists(partial):  # named, and the partial removed by the script
        return True
    try:
        return os.path.samefile(partial, output)  # named, stopped before removing the partial
    except OSError:
        return False
