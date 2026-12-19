"""What the Library page shows before any choice: the folders, the index and its trainings.

`read_library` reads the settings file and `library.json` (off the window's thread: the index of a
few hundred LoRAs is a few MB of JSON). The index is read even without folders, so that the data
of the user that wait for their file stay visible. `folders_changed` compares the folders of the
settings with those of the last complete scan; `first_scan_wanted` is the one scan the page starts
by itself (decision of the user, 2026-12-04): right after the first folder is added, when nothing
was ever scanned.
"""

import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from anima_merger.i18n import t, tn
from anima_merger.library.copies import Copies, find_copies, listed_runs
from anima_merger.library.index_file import index_path_for, load_index
from anima_merger.library.model import LibraryIndex
from anima_merger.library.runs import Run, pending_files, pending_runs, runs_of
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import IMAGE_LEVELS, SAFE_LIMIT, CivitaiChoice, load_settings

_NS = 1_000_000_000


@dataclass(frozen=True)
class LibraryState:
    folders: tuple[Path, ...]
    index: LibraryIndex
    index_path: Path
    runs: tuple[Run, ...]  # those listed: a training made only of copies is left out
    civitai: CivitaiChoice = "off"  # the sites the Library may ask
    image_limit: int = IMAGE_LEVELS[SAFE_LIMIT]  # the highest level of Civitai images shown
    copies: Copies = Copies()

    @classmethod
    def of(
        cls,
        folders: tuple[Path, ...],
        index: LibraryIndex,
        index_path: Path,
        civitai: CivitaiChoice = "off",
        image_limit: int = IMAGE_LEVELS[SAFE_LIMIT],
    ) -> "LibraryState":
        runs = runs_of(index)
        with_records = frozenset(record.path for record in index.file_data)
        copies = find_copies(runs, folders, with_records)
        return cls(
            folders, index, index_path, listed_runs(runs, copies), civitai, image_limit, copies
        )

    @property
    def images_root(self) -> Path:
        """Where the images of Civitai downloaded for this index are."""
        return RuntimePaths(self.index_path.parent).civitai_images_dir

    def with_index(self, index: LibraryIndex) -> "LibraryState":
        """The same folders and choices with an index just saved."""
        return LibraryState.of(self.folders, index, self.index_path, self.civitai, self.image_limit)


def read_library(settings_path: Path) -> LibraryState:
    """The folders and the index; the errors of the settings and of the index go on."""
    settings = load_settings(settings_path)
    path = index_path_for(settings, sys.platform, os.environ, Path.home())
    limit = IMAGE_LEVELS[settings.civitai_image_limit]
    return LibraryState.of(
        settings.library_dirs, load_index(path), path, settings.civitai_sites, limit
    )


def folders_changed(state: LibraryState) -> bool:
    """Whether the folders are not those of the last complete scan (or none was made)."""
    if not state.folders:
        return False
    return set(state.folders) != set(state.index.scanned_folders)


def first_scan_wanted(folders_before: tuple[Path, ...], state: LibraryState) -> bool:
    """Whether the page starts a scan by itself: the first folder was just added."""
    return not folders_before and bool(state.folders) and state.index.scanned_at_ns is None


def _when(ns: int) -> str:
    return datetime.fromtimestamp(ns / _NS).strftime("%Y-%m-%d %H:%M")


def status_lines(state: LibraryState) -> tuple[str, ...]:
    """The lines over the table: what there is, the last scan, what to do."""
    if not state.folders:
        lines = [
            t(
                "The Library has no folders yet. Add the folders where you keep LoRA files in "
                "the Settings page, then scan them."
            )
        ]
    else:
        trainings = tn("{count} training", "{count} trainings", len(state.runs))
        files = tn("{count} file", "{count} files", sum(len(run.files) for run in state.runs))
        lines = [t("{trainings}, {files} in the Library.", trainings=trainings, files=files)]
        scanned = state.index.scanned_at_ns
        if scanned is None:
            lines.append(t("The folders were not scanned yet: press Scan."))
        else:
            lines.append(t("Last scan: {when}.", when=_when(scanned)))
            if folders_changed(state):
                lines.append(t("The folders changed since the last scan: press Scan."))
    hidden = len(state.copies.hidden)
    if hidden:
        lines.append(
            tn(
                "{count} training is only an identical copy of one listed: its files are named "
                "in the detail of the one listed.",
                "{count} trainings are only identical copies of ones listed: their files are "
                "named in the detail of the ones listed.",
                hidden,
            )
        )
    waiting = len(pending_runs(state.index)) + len(pending_files(state.index))
    if waiting:
        lines.append(
            tn(
                "{count} record of your data waits for a file that is gone (see Waiting data).",
                "{count} records of your data wait for a file that is gone (see Waiting data).",
                waiting,
            )
        )
    return tuple(lines)
