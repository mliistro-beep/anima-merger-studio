"""The file name of a generated image: `<model>_s<seed>_<YYYYMMDD-HHMMSS>.png`.

The name of the model is made safe for a file system (the checkpoint may be called anything),
and a name that is already taken, by an image or by an unfinished `.partial` file, gets `-2`,
`-3`, ... before the suffix: an image is never replaced. Standard library only.
"""

import os
from datetime import datetime
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.preview.script_run import partial_path

IMAGE_SUFFIX = ".png"
MAX_STEM_CHARS = 80
MAX_SAME_NAME = 1000
_TIME_FORMAT = "%Y%m%d-%H%M%S"
_KEPT_PUNCTUATION = "._-"
_FIRST_NUMBER = 2


class ImageNameError(AnimaMergerError):
    """No free name was found for the image."""


def safe_stem(stem: str) -> str:
    """`stem` with everything but letters, digits, `.`, `_` and `-` changed to `_`, without a
    leading dot or dash, cut to MAX_STEM_CHARS; `image` when nothing is left."""
    kept = "".join(c if c.isalnum() or c in _KEPT_PUNCTUATION else "_" for c in stem)
    return kept.lstrip(".-")[:MAX_STEM_CHARS] or "image"


def image_file_name(model_stem: str, seed: int, now: datetime) -> str:
    """The name of the image of the model `model_stem` made with `seed` at `now`."""
    return f"{safe_stem(model_stem)}_s{seed}_{now.strftime(_TIME_FORMAT)}{IMAGE_SUFFIX}"


def is_taken(path: Path) -> bool:
    """True when something (a link included) has the name, or its unfinished file does."""
    return os.path.lexists(path) or os.path.lexists(partial_path(path))


def free_image_path(folder: Path, name: str) -> Path:
    """`folder / name`, or the first `<stem>-N<suffix>` that is not taken; ImageNameError when
    MAX_SAME_NAME names are."""
    first = folder / name
    base = Path(name)
    candidates = [first] + [
        folder / f"{base.stem}-{number}{base.suffix}"
        for number in range(_FIRST_NUMBER, MAX_SAME_NAME + 1)
    ]
    for path in candidates:
        if not is_taken(path):
            return path
    raise ImageNameError(
        f"{str(folder)!r}: {MAX_SAME_NAME} images already have the name {name!r} and its numbered "
        "forms. Move the old images away, or choose the name yourself with --out"
    )
