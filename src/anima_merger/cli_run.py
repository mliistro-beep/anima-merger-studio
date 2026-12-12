"""The guard every operation command (`merge`, `convert`, `remap`, `recipe`) runs inside.

An expected failure is a printed message and exit code 1, never a traceback; Ctrl+C (or a
`Cancelled` from the core) is exit code 130 with the command's own message. A closed output pipe
is not handled here: `main` turns it into exit code 141.
"""

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_CANCELLED,
    EXIT_OK,
    print_error,
    print_lines,
    progress_for,
)
from anima_merger.cli_events import active_sink
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import SafetensorsHeaderError
from anima_merger.core.jobs import Cancelled, ProgressFn

_MEGABYTE = 1_000_000


_HEADER_HINT = (
    "Only .safetensors files are read; .ckpt, .pt and .bin files are never loaded (use the "
    ".safetensors version of the model)"
)


def os_error_text(error: OSError) -> str:
    """A plain sentence, with what to do, for an error of the operating system."""
    name = "a file" if error.filename is None else repr(str(error.filename))
    if isinstance(error, FileNotFoundError):
        return f"{name} was not found. Check the path and the spelling of the name"
    if isinstance(error, PermissionError):
        return (
            f"{name} cannot be opened: permission denied. Check who may read it (and write the "
            "folder), or choose another file"
        )
    if isinstance(error, IsADirectoryError):
        return f"{name} is a folder, not a file. Give the path of a .safetensors file"
    reason = error.strerror or str(error)
    return f"{name}: {reason}. Check the file and the disk"


def _header_error_text(error: SafetensorsHeaderError) -> str:
    if error.own_advice:  # a scaled file, a changed file, an unreadable tensor: complete advice
        return str(error)
    return f"{str(error).rstrip('.')}. {_HEADER_HINT}"


def failure_text(error: Exception) -> str:
    """The sentence `guarded` would print for `error` (a header error, an OS error, or the
    message of a typed error), for a caller that adds its own context to it."""
    if isinstance(error, SafetensorsHeaderError):
        return _header_error_text(error)
    if isinstance(error, OSError):
        return os_error_text(error)
    return str(error)


def guarded(work: Callable[[], int | None], *, cancelled: str) -> int:
    """Run `work` and return the exit code: the one `work` returns, or 0 when it returns None.

    `cancelled` is printed on Ctrl+C.
    """
    try:
        code = work()
    except (KeyboardInterrupt, Cancelled):
        print_lines([cancelled], stderr=True)
        return EXIT_CANCELLED
    except BrokenPipeError:
        raise
    except SafetensorsHeaderError as exc:
        print_error(_header_error_text(exc), error=exc)
        return EXIT_BAD_INPUT
    except AnimaMergerError as exc:
        print_error(str(exc), error=exc)
        return EXIT_BAD_INPUT
    except OSError as exc:  # a missing or unreadable file
        print_error(os_error_text(exc), error=exc)
        return EXIT_BAD_INPUT
    return EXIT_OK if code is None else code


def free_space(folder: Path) -> tuple[int, int]:
    """(device id, free bytes) of the file system of the existing `folder`."""
    return os.stat(folder).st_dev, shutil.disk_usage(folder).free


def size_of(path: Path) -> int | None:
    """The size of a file just written, or None when it cannot be read back."""
    try:
        return path.stat().st_size
    except OSError:
        return None


def byte_progress(stream: TextIO, phase: str) -> ProgressFn | None:
    """Progress in bytes shown as `phase MB done/total` in place, or None off a terminal."""
    if active_sink() is not None:  # events carry the bytes: no rounding, no "MB" in the name
        return progress_for(stream, phase, unit="bytes")
    show = progress_for(stream, f"{phase} MB")
    if show is None:
        return None
    shown = show
    return lambda done, total: shown(done // _MEGABYTE, total // _MEGABYTE)
