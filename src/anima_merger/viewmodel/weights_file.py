"""The compact weights text as a small file: copy it to another page, keep it, share it."""

import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Final

from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.core.safe_write import write_text_file
from anima_merger.core.weights_text import MAX_TEXT_CHARS
from anima_merger.i18n import t

SUFFIX: Final = ".txt"
_MAX_BYTES: Final = MAX_TEXT_CHARS * 4  # UTF-8 takes at most four bytes a character


class WeightsFileError(AnimaMergerError):
    """The weights file could not be read or written; the message says what to do."""


def _not_a_file(path: Path) -> WeightsFileError:
    return WeightsFileError(
        t(
            "{path} is not a file that can be read. Choose a small text file that holds the "
            "weights, such as global=0.5, blocks.0-13=0.2",
            path=short_text(str(path)),
        )
    )


def _too_big(path: Path) -> WeightsFileError:
    return WeightsFileError(
        t(
            "{name} is too big to be a weights text (more than {maximum} characters). Choose "
            "the file you saved from this page",
            name=short_text(path.name),
            maximum=MAX_TEXT_CHARS,
        )
    )


def _read_limited(path: Path) -> bytes:
    """At most `_MAX_BYTES + 1` bytes of a regular file: a pipe or a device is refused without
    waiting (O_NONBLOCK), and a file that grew after being looked at is still cut."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOCTTY)
    except (FileNotFoundError, NotADirectoryError):
        raise _not_a_file(path) from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _not_a_file(path)
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return handle.read(_MAX_BYTES + 1)
    finally:
        os.close(fd)


def read_weights_file(path: Path) -> str:
    """The text of a weights file, trimmed; the content is checked later by the parser."""
    try:
        data = _read_limited(path)
    except WeightsFileError:
        raise
    except ValueError:  # a NUL byte in the path
        raise _not_a_file(path) from None
    except OSError as problem:
        raise WeightsFileError(
            t(
                "{name} cannot be read ({reason}). Check the file and its permissions",
                name=short_text(path.name),
                reason=problem.strerror or problem,
            )
        ) from None
    if len(data) > _MAX_BYTES:
        raise _too_big(path)
    try:
        return data.decode("utf-8").strip()
    except UnicodeDecodeError:
        raise WeightsFileError(
            t(
                "{name} is not text in UTF-8. Choose the text file you saved from this page",
                name=short_text(path.name),
            )
        ) from None


def final_weights_path(dest: Path) -> Path:
    """The file that is really written for `dest`: `.txt` is added when the name lacks it."""
    return dest if dest.suffix.lower() == SUFFIX else dest.with_name(dest.name + SUFFIX)


def _never(_path: Path) -> bool:
    return False


def save_weights_file(
    text: str, dest: Path, *, confirm_replace: Callable[[Path], bool] = _never
) -> Path | None:
    """Write the text to `dest` (`.txt` is added when missing) and return the path written.

    The final name is worked out before anything is written. `dest` is what the file dialog
    confirmed: when the final name is `dest` itself, an existing file is replaced (the dialog
    asked). When adding `.txt` made a name the dialog did not confirm and a file of that name
    exists, `confirm_replace` is asked; without a yes nothing is written and None is returned.
    A file is never replaced otherwise.
    """
    target = final_weights_path(dest)
    if not target.parent.is_dir():
        raise WeightsFileError(
            t(
                "the folder {folder} does not exist. Choose a folder that exists",
                folder=short_text(str(target.parent)),
            )
        )
    overwrite = False
    if target.exists():
        if target != dest and not confirm_replace(target):
            return None
        overwrite = True
    try:
        return write_text_file(text, target, suffix=SUFFIX, overwrite=overwrite)
    except SafeWriteError as problem:
        raise WeightsFileError(str(problem)) from None
