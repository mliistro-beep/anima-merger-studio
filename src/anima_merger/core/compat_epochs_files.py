"""The epochs of one training in a folder: headers only, never tensor data.

Only the regular `.safetensors` files of the folder itself are looked at (sub-folders are not
entered, folder links are not followed, pickle-based files are never opened: the same rules as
`inspect`, `core.inspect.scan`). The files are grouped by training: `ss_output_name` when the
metadata has a readable one, else the file name without the extension and without the `-0000NN`
suffix. One group is the answer; none or several are a typed error that says what to do. A folder
with more than `MAX_FOLDER_FILES` .safetensors files is refused before any header is read: it is
not a folder of one training, and reading that many headers would take long for nothing. The names
of the groups come from file metadata and file names: they are shown escaped and shortened
(`core.analyze_types.shown_name`).
"""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.core.analyze_types import shown_name
from anima_merger.core.compat_epochs_meta import read_epoch_meta
from anima_merger.core.compat_errors import EpochFolderError
from anima_merger.core.inspect.scan import InspectPathError, scan_inputs
from anima_merger.core.io import SafetensorsHeader, read_header
from anima_merger.core.messages import message

MAX_FOLDER_FILES: Final = 200


@dataclass(frozen=True)
class EpochGroup:
    """The files of one training: its name (escaped and shortened) and their headers."""

    name: str
    headers: tuple[SafetensorsHeader, ...]


def _files_in(folder: Path) -> tuple[Path, ...]:
    if folder.exists() and not folder.is_dir():
        raise EpochFolderError(
            message(
                folder,
                "this is not a folder",
                "Give the folder that holds the epochs, or give the epoch files themselves",
            )
        )
    try:
        return scan_inputs([folder], recursive=False).files
    except InspectPathError as error:
        raise EpochFolderError(str(error)) from error


def find_epoch_files(folder: Path) -> EpochGroup:
    """The files of the one training in `folder`.

    Raises EpochFolderError (no folder, no .safetensors file, too many of them, or files of
    several trainings: it lists them and says to pass the files explicitly); the errors of
    reading a header propagate and name the file."""
    files = _files_in(Path(folder))
    if not files:
        raise EpochFolderError(
            message(
                Path(folder),
                "there are no .safetensors files in this folder",
                "Give the folder that holds the epochs (the files of the training), or give the "
                "files themselves",
            )
        )
    if len(files) > MAX_FOLDER_FILES:
        raise EpochFolderError(
            message(
                Path(folder),
                f"this folder holds {len(files)} .safetensors files, more than the "
                f"{MAX_FOLDER_FILES} that one training can have",
                "Pass the epoch files explicitly (the files of one training), or put them in a "
                "folder of their own",
            )
        )
    groups: dict[str, list[SafetensorsHeader]] = defaultdict(list)
    for path in files:
        header = read_header(path)
        meta = read_epoch_meta(header)
        groups[meta.output_name or meta.stem].append(header)
    if len(groups) > 1:
        listed = ", ".join(
            f"{shown_name(name)!r} ({len(items)} file{'s' if len(items) != 1 else ''})"
            for name, items in groups.items()
        )
        raise EpochFolderError(
            message(
                Path(folder),
                f"this folder holds files of {len(groups)} different trainings: {listed}",
                "Pass the epoch files explicitly (the files of one training), or put them in a "
                "folder of their own",
            )
        )
    ((name, headers),) = groups.items()
    return EpochGroup(shown_name(name), tuple(headers))
