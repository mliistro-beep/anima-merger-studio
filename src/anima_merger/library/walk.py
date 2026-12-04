"""The `.safetensors` files under the Library folders: `find_lora_files`.

Unlike `inspect`, links to folders are followed: the user keeps links to training folders in
other places (Krita's `loras` folder, for example). A folder reached through a link is entered
only when it was not walked yet, so a link loop ends. Each real file is kept once, under a path
that goes through no link when there is one, else under the first path in sorted order (the
folders are walked in sorted order too). Only regular files whose name ends in `.safetensors`
(any letter case) count; pickle-based files and partial downloads are never opened. A folder
that does not exist or cannot be listed is reported, not skipped silently.
"""

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.inspect.scan import SAFETENSORS_SUFFIX


@dataclass(frozen=True)
class LoraFiles:
    """The files found (sorted by path) and the folders that could not be looked through."""

    files: tuple[Path, ...]
    missing_folders: tuple[Path, ...]
    unreadable_folders: tuple[Path, ...]


class _Finder:
    def __init__(self) -> None:
        self.chosen: dict[Path, Path] = {}  # real file -> the path it is kept under
        self.entered: set[Path] = set()  # real folders already walked
        self.entered_directly: set[Path] = set()  # ... under their own path, through no link
        self.unreadable: set[Path] = set()

    def add(self, path: Path) -> None:
        if not path.name.lower().endswith(SAFETENSORS_SUFFIX) or not path.is_file():
            return
        real = path.resolve()
        current = self.chosen.get(real)
        # the path without links wins; among paths through links, the first in sorted order,
        # so that the path (and the training it belongs to) does not depend on the folder order
        if current is None or (current != real and (path == real or path < current)):
            self.chosen[real] = path

    def walk(self, top: Path) -> None:
        def failed(error: OSError) -> None:
            self.unreadable.add(Path(os.fsdecode(error.filename or top)))

        for root, dirnames, filenames in os.walk(top, followlinks=True, onerror=failed):
            base = Path(root)
            real = base.resolve()
            direct = base == real
            # A folder seen through a link is walked again under its own path, so that its files
            # are kept under a path without links; a path without links cannot make a loop.
            if real in self.entered_directly or (real in self.entered and not direct):
                dirnames.clear()
                continue
            self.entered.add(real)
            if direct:
                self.entered_directly.add(real)
            dirnames.sort()
            for name in sorted(filenames):
                self.add(base / name)


def find_lora_files(folders: Iterable[Path]) -> LoraFiles:
    """The LoRA files under `folders` (see the module text)."""
    finder = _Finder()
    missing: list[Path] = []
    # in sorted order, so that a file reached through links in two folders is kept under the
    # same path whatever the order of the folders in the settings
    for folder in sorted(Path(os.path.abspath(folder)) for folder in folders):
        top = folder
        if not top.is_dir():
            missing.append(top)
            continue
        finder.walk(top)
    return LoraFiles(
        files=tuple(sorted(finder.chosen.values())),
        missing_folders=tuple(missing),
        unreadable_folders=tuple(sorted(finder.unreadable)),
    )
