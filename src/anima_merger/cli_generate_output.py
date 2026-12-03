"""Where the image of `generate` is written, and the cleanup of what the script leaves.

With `--out` the file is checked like the destinations of the other commands (a new file with the
right suffix in an existing, writable folder), and an unfinished `NAME.png.partial` beside it
refuses the name too: the script writes the image to that file first, and the app removes it when
a run does not finish, so it must be sure the file is its own. Without `--out` the image goes in
the folder of the images (`runtime/images_dir.py`: the one of the settings, else the default), with
a name made of the model, the seed and the time (`preview/output_name.py`).
"""

import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from anima_merger.core.atomic_file import check_destination, check_folder_writable
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message
from anima_merger.preview.output_name import (
    IMAGE_SUFFIX,
    MAX_SAME_NAME,
    ImageNameError,
    free_image_path,
    image_file_name,
    is_taken,
    safe_stem,
)
from anima_merger.preview.script_run import partial_path
from anima_merger.runtime.images_dir import images_folder, unusable_reason
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import Settings


class ImagesFolderNotMakeable(AnimaMergerError):
    """The folder of the images is not there and could not be made. The page says it in its own
    words, from `folder` and `reason`."""

    def __init__(self, folder: Path, code: int) -> None:
        self.folder = folder
        self.reason = os.strerror(code)
        super().__init__(
            message(
                folder,
                f"the folder for the images could not be made ({self.reason})",
                "Choose another one in the settings file ('images_dir'), or use --out",
            )
        )


Clock = Callable[[], datetime]
GRID_FILE_NAME = "grid.json"
_GRID_TIME_FORMAT = "%Y%m%d-%H%M%S"


def check_image_destination(out: Path) -> Path:
    """`out` (an absolute path) when the image may be written there: a new .png in an existing,
    writable folder with no unfinished image of an earlier run beside it. Else AnimaMergerError
    (SafeWriteError included). The Preview page checks its file with it too."""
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
    folder = images_folder(settings, paths)
    if not os.path.lexists(folder):
        problem = unusable_reason(folder)  # it is made with the first image
        if problem is not None:
            raise ImagesFolderNotMakeable(folder, problem)
        return folder
    if not os.path.isdir(folder):
        raise AnimaMergerError(
            message(
                folder,
                "the folder for the images is not a folder",
                "Choose another one in the settings file ('images_dir'), or use --out",
            )
        )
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
        return check_image_destination(Path(os.path.abspath(out)))
    name = image_file_name(model_stem, seed, clock())
    return free_image_path(_folder_of_images(settings, paths), name)


def _given_grid_folder(out: Path) -> Path:
    folder = Path(os.path.abspath(out))
    if folder.is_dir():
        check_folder_writable(folder / GRID_FILE_NAME)
    elif not folder.parent.is_dir():
        raise AnimaMergerError(
            message(
                folder,
                "the folder that should hold the grid folder does not exist",
                "Make it, or choose another --out",
            )
        )
    else:
        check_folder_writable(folder)
    return folder


def resolve_grid_folder(
    out: Path | None,
    settings: Settings,
    paths: RuntimePaths,
    model_stem: str,
    clock: Clock,
    prefix: str = "grid",
) -> Path:
    """The folder of a grid: `out`, or a new `<prefix>_<model>_<time>` in the folder of the images
    (`-2`, `-3`, ... when that name is taken). Nothing is made here; AnimaMergerError when no
    grid can be written there."""
    if out is not None:
        return _given_grid_folder(out)
    folder = _folder_of_images(settings, paths)
    name = f"{prefix}_{safe_stem(model_stem)}_{clock().strftime(_GRID_TIME_FORMAT)}"
    candidates = [name, *(f"{name}-{number}" for number in range(2, MAX_SAME_NAME + 1))]
    for candidate in candidates:
        if not is_taken(folder / candidate):
            return folder / candidate
    raise ImageNameError(
        f"{str(folder)!r}: {MAX_SAME_NAME} grid folders already have the name {name!r} and its "
        "numbered forms. Move the old ones away, or choose the folder yourself with --out"
    )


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
