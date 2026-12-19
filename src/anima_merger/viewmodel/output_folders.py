"""The folders the output files are proposed in: one for checkpoints, one for LoRAs (no Qt).

Both are optional and only decide where Browse of an Output file opens: the user still chooses
the name and may go anywhere else (decision of 2026-12-12). Without one, or when it is not there
now, Browse opens where it did before, in the folder of the input. A folder is saved at once and
alone, like the folders of the Library; the command line does not use them.
"""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import N_, t
from anima_merger.runtime.images_dir import RiskyPlace, risky_place
from anima_merger.runtime.settings import Settings, load_settings, save_settings, with_output_dir


class OutputKind(StrEnum):
    """What an output file is."""

    CHECKPOINT = "checkpoint"
    LORA = "lora"


_FIELDS = {
    OutputKind.CHECKPOINT: "checkpoint_output_dir",
    OutputKind.LORA: "lora_output_dir",
}
_RISKS = {
    RiskyPlace.CACHE: N_(
        "{path}: this folder is in a cache folder (like .cache), which is hidden, and cleaning "
        "programs may delete what is in it. Choose another folder for the models you want to keep."
    ),
    RiskyPlace.TEMPORARY: N_(
        "{path}: this folder is among the temporary files: the system may delete the models in "
        "it, for example when the computer starts again, and may keep them in RAM, which a "
        "checkpoint can fill. Choose another folder."
    ),
}


class OutputFolderRefused(AnimaMergerError):
    """The folder given cannot be an output folder; the message says what to do."""


@dataclass(frozen=True)
class SavedFolder:
    settings: Settings  # as written

    def folder_of(self, kind: OutputKind) -> Path | None:
        return output_folder(self.settings, kind)


def output_folder(settings: Settings, kind: OutputKind) -> Path | None:
    """The folder the user chose for the files of `kind`, or None."""
    if kind is OutputKind.CHECKPOINT:
        return settings.checkpoint_output_dir
    return settings.lora_output_dir


def save_output_folder(settings_path: Path, kind: OutputKind, text: str) -> SavedFolder:
    """Save the folder written in `text` for the files of `kind`; an empty text takes it away.
    The other choices stay as they are in the file. It looks at the folder on the caller's thread,
    like the folders of the Library: the window that chose it has just read the same disk."""
    written = text.strip()
    if written and not os.path.isabs(written):
        raise OutputFolderRefused(
            t("Write the full path of a folder, or choose it with Browse. It was not saved.")
        )
    if written and not os.path.isdir(written):
        raise OutputFolderRefused(
            t(
                "{folder}: this folder does not exist, so it was not saved. Check the spelling "
                "and that the disk is connected, or make the folder first.",
                folder=repr(written),
            )
        )
    settings = with_output_dir(load_settings(settings_path), _FIELDS[kind], written or None)
    save_settings(settings_path, settings)
    return SavedFolder(settings)


def output_start(
    settings_path: Path, kind: Callable[[], OutputKind | None], input_path: Callable[[], str]
) -> Callable[[], str]:
    """Where Browse of an output starts, asked at each click: the folder chosen for `kind` when
    it is there, else `input_path` (the folder of the input, as `browse_start` reads it)."""

    def start() -> str:
        wanted = kind()
        folder = None if wanted is None else _saved_folder(settings_path, wanted)
        return input_path() if folder is None else str(folder)

    return start


def _saved_folder(settings_path: Path, kind: OutputKind) -> Path | None:
    try:
        folder = output_folder(load_settings(settings_path), kind)
    except AnimaMergerError:
        return None  # the Settings page says what is wrong with the file; Browse still opens
    return folder if folder is not None and os.path.isdir(folder) else None


def kind_of_converted(*, is_lora: bool | None, remap: bool) -> OutputKind | None:
    """What Convert writes: a file of the kind of its input (`is_lora` None: not read yet), and
    only LoRAs are remapped."""
    if is_lora is None:
        return OutputKind.LORA if remap else None
    return OutputKind.LORA if is_lora else OutputKind.CHECKPOINT


def folder_note(folder: Path | None, platform: str, env: Mapping[str, str], home: Path) -> str:
    """What to know about a saved folder, or "". It reads the disk, which may be slow."""
    if folder is None:
        return ""
    path = repr(str(folder))
    if not os.path.isdir(folder):
        return t(
            "{path}: this folder is not there now (a disk not connected?). Until it is back, "
            "Browse opens in the folder of the input file, as without a folder here.",
            path=path,
        )
    risk = risky_place(folder, platform, env, home)
    return "" if risk is None else t(_RISKS[risk], path=path)
