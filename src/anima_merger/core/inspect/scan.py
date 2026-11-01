"""Find the model files to inspect: validate the inputs, walk folders, never follow folder links.

Rules, all of them about safety and stability:
- only regular files whose name ends in `.safetensors` (any letter case) are inspected; partial
  downloads (`.safetensors.part0`) and anything else are not;
- pickle-based model files (.ckpt, .pt, .pth, .bin, any letter case) are only recorded, never
  opened, in folders and when given directly;
- folder links are not followed (they make loops) but recorded; file links are followed and the
  same real file is inspected once, under its real path when it was found, else under a link;
- a folder that cannot be listed is recorded, not skipped silently.
"""

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message

SAFETENSORS_SUFFIX = ".safetensors"
PICKLE_SUFFIXES = (".ckpt", ".pt", ".pth", ".bin")


class InspectPathError(AnimaMergerError):
    """A path given to the inspector does not exist or is not something it can look at."""


@dataclass(frozen=True)
class FileScan:
    """The outcome of looking through the inputs, before any file is opened."""

    files: tuple[Path, ...]
    skipped_links: tuple[Path, ...]
    ignored: tuple[Path, ...]
    unreadable_folders: tuple[Path, ...]


def scan_inputs(paths: Iterable[str | os.PathLike[str]], *, recursive: bool) -> FileScan:
    """Validate every input first, then collect the files; InspectPathError on a bad input."""
    inputs = [Path(p).absolute() for p in paths]
    for path in inputs:
        _validate(path)
    collector = _Collector()
    for path in inputs:
        if path.is_dir():
            collector.walk(path, recursive=recursive)
        else:
            collector.add_file(path)
    return collector.result()


def _validate(path: Path) -> None:
    if not path.exists():
        raise InspectPathError(
            message(
                path,
                "this path does not exist",
                "Check the spelling, or that the drive or folder is connected",
            )
        )
    if path.is_dir():
        return
    if not path.is_file():
        raise InspectPathError(
            message(
                path,
                "this is neither a file nor a folder",
                "Choose a .safetensors file or a folder that contains some",
            )
        )
    if not _is_model_name(path) and not _is_pickle_name(path):
        raise InspectPathError(
            message(
                path,
                "this is not a .safetensors file",
                "Only .safetensors model files can be inspected; choose one, or a folder",
            )
        )


def _is_model_name(path: Path) -> bool:
    return path.name.lower().endswith(SAFETENSORS_SUFFIX)


def _is_pickle_name(path: Path) -> bool:
    return path.name.lower().endswith(PICKLE_SUFFIXES)


class _Collector:
    def __init__(self) -> None:
        self._chosen: dict[Path, Path] = {}  # real path -> the path it is reported under
        self._links: set[Path] = set()
        self._ignored: set[Path] = set()
        self._unreadable: set[Path] = set()

    def add_file(self, path: Path) -> None:
        if _is_pickle_name(path):
            self._ignored.add(path)
        elif _is_model_name(path):
            self._add_model(path)

    def _add_model(self, path: Path) -> None:
        if not path.is_file():  # a broken link, or something that is not a regular file
            if path.is_symlink():
                self._links.add(path)
            return
        real = path.resolve()
        current = self._chosen.get(real)
        if current is None or (current.is_symlink() and not path.is_symlink()):
            self._chosen[real] = path

    def result(self) -> FileScan:
        return FileScan(
            files=tuple(sorted(self._chosen.values())),
            skipped_links=tuple(sorted(self._links)),
            ignored=tuple(sorted(self._ignored)),
            unreadable_folders=tuple(sorted(self._unreadable)),
        )

    def walk(self, top: Path, *, recursive: bool) -> None:
        """Add the files under `top`; folder links are recorded, unlistable folders too."""

        def failed(error: OSError) -> None:
            # os.walk reports the folder it failed to list in `filename`.
            self._unreadable.add(Path(os.fsdecode(error.filename or top)))

        for root, dirnames, filenames in os.walk(top, followlinks=False, onerror=failed):
            base = Path(root)
            if recursive:
                self._links.update(base / name for name in dirnames if (base / name).is_symlink())
            else:
                dirnames.clear()
            for name in filenames:
                self.add_file(base / name)
