"""What the Settings and Preview pages say about the folder of the images (no Qt).

The folder in use, the images left in the `generated` folder when another one is in use, the
space taken (counted, never freed: the app deletes no image) and a warning for a place where
images are hidden or deleted. The reads are done off the window's thread by the widgets.
"""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from anima_merger.cli_generate_context import Context, load_context
from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import N_, t
from anima_merger.jobs.display import human_size
from anima_merger.runtime.images_dir import RiskyPlace, images_folder, risky_place

MAX_COUNTED = 50_000  # entries looked at: a folder of the user may hold a whole photo archive
_RISKS = {
    RiskyPlace.CACHE: N_(
        "{path}: this folder is in a cache folder (like .cache), which is hidden: the images may "
        "stay there and take space without you noticing, and cleaning programs may delete them. "
        "A folder among your pictures is easier to find."
    ),
    RiskyPlace.TEMPORARY: N_(
        "{path}: this folder is among the temporary files: the images may be deleted by the "
        "system, for example when the computer starts again, and may be kept in RAM. Choose "
        "another folder for the images you want to keep."
    ),
}


@dataclass(frozen=True)
class ImagesPlace:
    """The folder in use (None when it cannot be known: `problem` says why)."""

    folder: Path | None
    chosen: bool  # in the settings; else it is the default
    old: Path | None  # the `generated` folder, when another one is in use and it has files
    problem: str = ""
    exists: bool = False
    default: Path | None = None  # where the images go when no folder is chosen


@dataclass(frozen=True)
class FolderState:
    exists: bool
    risk: RiskyPlace | None  # links followed


@dataclass(frozen=True)
class FolderUsage:
    files: int
    size: int
    complete: bool  # False: there is more than was counted


def read_images_place(load: Callable[[], Context] = load_context) -> ImagesPlace:
    """The folder of the images, read now; a problem is in the result, never an exception."""
    try:
        context = load()
        folder = images_folder(context.settings, context.paths)
        generated = context.paths.generated_dir
        inside = folder.is_relative_to(generated)
        old = generated if not inside and _has_entries(generated) else None
        chosen = context.settings.images_dir is not None
        default = context.paths.default_images_dir
        return ImagesPlace(folder, chosen, old, exists=os.path.isdir(folder), default=default)
    except (AnimaMergerError, OSError) as problem:
        return ImagesPlace(None, chosen=False, old=None, problem=str(problem))


def read_folder_state(
    folder: Path, platform: str, env: Mapping[str, str], home: Path
) -> FolderState:
    """Read from the disk, which may be slow: not on the window's thread."""
    return FolderState(os.path.isdir(folder), risky_place(folder, platform, env, home))


def _has_entries(folder: Path) -> bool:
    try:
        with os.scandir(folder) as entries:
            return any(True for _ in entries)
    except OSError:
        return False


def folder_usage(folder: Path, limit: int = MAX_COUNTED) -> FolderUsage:
    """The files under `folder` and their size; links are not followed. At most `limit` entries
    are looked at."""
    usage = FolderUsage(0, 0, complete=True)
    waiting = [folder]
    seen = 0
    while waiting:
        current = waiting.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if seen == limit:
                        return replace(usage, complete=False)
                    seen += 1
                    if entry.is_dir(follow_symlinks=False):
                        waiting.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        size = entry.stat(follow_symlinks=False).st_size
                        usage = replace(usage, files=usage.files + 1, size=usage.size + size)
        except FileNotFoundError:
            usage = replace(usage, complete=usage.complete and current == folder and seen == 0)
        except OSError:
            usage = replace(usage, complete=False)
    return usage


def read_space(place: ImagesPlace) -> FolderUsage | None:
    """None when there is no folder to count."""
    return folder_usage(place.folder) if place.folder is not None and place.exists else None


def in_use_text(place: ImagesPlace) -> str:
    """The line of the Settings page."""
    if place.folder is None:
        return place.problem
    if place.chosen:
        return t("In use now: {path} (from the settings).", path=repr(str(place.folder)))
    return t("In use now: {path} (the default folder).", path=repr(str(place.folder)))


def old_text(place: ImagesPlace) -> str:
    if place.old is None:
        return ""
    return t(
        "Files made before are still in {path}. The app does not move or delete them.",
        path=repr(str(place.old)),
    )


def target_folder(place: ImagesPlace | None, out: str) -> Path | None:
    """The folder of the next image: that of the file `out`, when one was chosen."""
    if out.strip():
        return Path(os.path.abspath(out.strip())).parent
    return None if place is None else place.folder


def typed_folder(place: ImagesPlace | None, typed: str) -> Path | None:
    """The folder the field of the Settings page means; empty is the default one."""
    if typed.strip():
        return Path(typed.strip())
    return None if place is None else place.default


def is_pending(typed: str, saved: Path | None) -> bool:
    """Whether the field of the Settings page holds another choice than the saved one."""
    return (Path(os.path.normpath(typed.strip())) if typed.strip() else None) != saved


def pending_text(place: ImagesPlace | None, *, refused: bool = False) -> str:
    """Under the field of the Settings page, while its choice is not saved (`refused`: it was
    tried and cannot be)."""
    if refused:
        return t("This folder cannot be used: choose another one, or press Reload to go back.")
    if place is None or place.folder is None:
        return t("Not saved yet: press Save.")
    return t(
        "Not saved yet: press Save. Until then the images go to {path}",
        path=repr(str(place.folder)),
    )


def unsaved_text(typed: str, *, refused: bool = False) -> str:
    """In the Preview page, while the choice of the Settings page is not saved."""
    if refused:
        return t(
            "The folder written in the Settings, {path}, cannot be used: choose another one there.",
            path=repr(typed.strip()),
        )
    if not typed.strip():
        return t(
            "In the Settings you chose the default folder but did not save: press Save there to "
            "use it."
        )
    return t(
        "In the Settings you wrote {path} but did not save: press Save there to use it.",
        path=repr(typed.strip()),
    )


def target_text(place: ImagesPlace | None, out: str) -> str:
    """The line of the Preview page ("" until the folder is known)."""
    folder = target_folder(place, out)
    if folder is not None:
        return t("The images go to: {path}", path=str(folder))
    return "" if place is None else place.problem


def usage_text(usage: FolderUsage | None) -> str:
    if usage is None:
        return ""
    size = human_size(usage.size)
    if not usage.complete:
        return t("Space taken: at least {files} files, {size}.", files=usage.files, size=size)
    if usage.files == 0:
        return t("Space taken: the folder is empty.")
    if usage.files == 1:
        return t("Space taken: 1 file, {size}.", size=size)
    return t("Space taken: {files} files, {size}.", files=usage.files, size=size)


def risk_text(folder: Path | None, platform: str, env: Mapping[str, str], home: Path) -> str:
    """Why `folder` is not a good place for the images by its name alone, or "" (no disk read)."""
    if folder is None:
        return ""
    risk = risky_place(folder, platform, env, home, follow_links=False)
    return explained_risk(folder, risk)


def explained_risk(folder: Path, risk: RiskyPlace | None) -> str:
    return "" if risk is None else t(_RISKS[risk], path=repr(str(folder)))
