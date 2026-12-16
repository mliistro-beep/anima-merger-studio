"""The `anima-merger library` command: the LoRA Library from the terminal.

The folders are kept in the settings file, the index in `library.json` in the data folder. A LoRA
file is never written. Every change to the index reads it again just before saving, so a change
made meanwhile by the window is not lost; a scan lays its files over the user's data as they are
then (`library.scan.rebase_scan`). Ctrl+C during a scan stops it and saves what was read.
"""

import argparse
import dataclasses
import functools
import os
import signal
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType

from pydantic import ValidationError

from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_OK,
    clear_progress,
    print_error,
    print_lines,
    progress_for,
)
from anima_merger.cli_library_civitai import (
    CIVITAI_OFF,
    GIVE_FILE_OR_ALL,
    civitai_lines,
    lookup_lines,
    site_choice_lines,
)
from anima_merger.cli_library_format import (
    CANCELLED,
    FORGET_WHAT,
    NOTHING_TO_CHANGE,
    SAVED,
    folder_added_line,
    folder_lines,
    folder_removed_line,
    forget_line,
    import_lines,
    list_lines,
    pending_lines,
    scan_lines,
    show_lines,
    state_lines,
)
from anima_merger.cli_library_images import download as download_images
from anima_merger.cli_library_images import images_root
from anima_merger.cli_library_images import prune as prune_images
from anima_merger.cli_library_images import state_lines as image_state_lines
from anima_merger.cli_library_pictures import cover_line, picture_lines
from anima_merger.cli_run import guarded
from anima_merger.core.blockmap.labels import read_labels
from anima_merger.core.hashing import sha256_of_file
from anima_merger.library.civitai_client import fetch_json
from anima_merger.library.civitai_info import read_civitai_infos
from anima_merger.library.civitai_lookup import (
    civitai_of,
    look_up,
    lookup_targets,
    sites_of,
    with_lookup,
)
from anima_merger.library.civitai_pictures import file_civitai_pictures, run_pictures
from anima_merger.library.edit import (
    KEEP,
    DataChange,
    Keep,
    choose_cover,
    choose_epoch,
    clear_choice,
    clear_cover,
    forget_pending,
    not_in_library,
    set_file_data,
    set_run_data,
    split_words,
)
from anima_merger.library.index_file import (
    index_lock,
    index_path_for,
    load_index,
    save_index,
)
from anima_merger.library.labels_import import import_labels
from anima_merger.library.model import LibraryIndex
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.library.pictures_scan import scan_pictures
from anima_merger.library.runs import file_record_of, run_of, runs_of
from anima_merger.library.scan import rebase_scan, scan_library
from anima_merger.library.search import LibraryQuery, search
from anima_merger.runtime.data_dir import settings_file
from anima_merger.runtime.data_dir_access import prepare_data_dir
from anima_merger.runtime.images_dir import images_folder, pictures_dir
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import (
    IMAGE_LEVELS,
    Settings,
    load_settings,
    save_settings,
    validation_problems,
    with_civitai_images,
    with_civitai_sites,
    with_library_dir,
    without_library_dir,
)

_PLATFORM = sys.platform
PAUSE_SECONDS = 1.0  # between two requests to Civitai: a polite pace for a whole Library


def _settings_path() -> Path:
    return settings_file(_PLATFORM, os.environ, Path.home())


def _index_path(settings: Settings) -> Path:
    return index_path_for(settings, _PLATFORM, os.environ, Path.home())


@contextmanager
def _locked_index(settings: Settings) -> Iterator[Path]:
    """The Library file, held until the block ends: load it inside, change it and save it."""
    path = _index_path(settings)
    print_lines(prepare_data_dir(RuntimePaths(path.parent)), stderr=True)
    with index_lock(path):
        yield path


def _full(text: str) -> Path:
    return Path(os.path.normpath(os.path.abspath(text)))


def _indexed(index: LibraryIndex, text: str) -> Path:
    """The path under which the index lists the file `text` (it may list it through a link)."""
    given = _full(text)
    if any(item.path == given for item in index.files):
        return given
    real = given.resolve()
    found = next((item.path for item in index.files if item.path.resolve() == real), None)
    return given if found is None else found


def _indexed_picture(index: LibraryIndex, text: str, extra: tuple[FoundPicture, ...]) -> Path:
    """The path under which the index lists the picture `text` (it may list it through a
    link), as `_indexed` does for a LoRA file; `extra`: the images of Civitai of the training."""
    given = _full(text)
    known = (*(item.path for item in index.pictures), *(item.picture.path for item in extra))
    if given in known:
        return given
    real = given.resolve()
    return next((path for path in known if path.resolve() == real), given)


def _images_dir(settings: Settings, index_path: Path) -> Path:
    """The folder of this app's images, where generated pictures of the LoRAs are looked for."""
    paths = RuntimePaths(
        index_path.parent, _PLATFORM, pictures_dir(_PLATFORM, os.environ, Path.home())
    )
    return images_folder(settings, paths)


def _hash(path: Path) -> str:
    return sha256_of_file(path)


def _fetch(url: str) -> object | None:
    return fetch_json(url)


def _pause() -> None:
    time.sleep(PAUSE_SECONDS)


def _state() -> int:
    settings = load_settings(_settings_path())
    index = load_index(_index_path(settings)) if settings.library_dirs else LibraryIndex()
    print_lines(state_lines(settings.library_dirs, index, len(runs_of(index))))
    return EXIT_OK


def _folders(args: argparse.Namespace) -> int:
    path = _settings_path()
    settings = load_settings(path)
    if args.folders_action is None:
        print_lines(folder_lines(settings.library_dirs))
        return EXIT_OK
    folder = _full(args.folder)
    if args.folders_action == "add":
        if not folder.is_dir():
            print_error(
                f"{str(folder)!r}: this folder does not exist. Check the spelling, or that the "
                "drive is connected"
            )
            return EXIT_BAD_INPUT
        save_settings(path, with_library_dir(settings, folder))
        print_lines([folder_added_line(folder)])
        return EXIT_OK
    changed = without_library_dir(settings, folder)
    if changed != settings:
        save_settings(path, changed)
    print_lines([folder_removed_line(folder, was_there=changed != settings)])
    return EXIT_OK


@contextmanager
def _ctrl_c_stops() -> Iterator[Callable[[], bool]]:
    """While inside, Ctrl+C asks the work to stop (it saves what it has) instead of killing it."""
    asked: list[bool] = []

    def ask(signum: int, frame: FrameType | None) -> None:
        del signum, frame
        asked.append(True)

    previous = signal.signal(signal.SIGINT, ask)
    try:
        yield lambda: bool(asked)
    finally:
        signal.signal(signal.SIGINT, previous)


def _scan() -> int:
    settings = load_settings(_settings_path())
    if not settings.library_dirs:
        print_lines(folder_lines(()))
        return EXIT_OK
    index_path = _index_path(settings)
    start = load_index(index_path)
    moved = progress_for(sys.stderr, "Looking for moved files (SHA-256)")
    try:
        with _ctrl_c_stops() as stop:
            outcome = scan_library(
                start,
                settings.library_dirs,
                progress=progress_for(sys.stderr, "Reading LoRA files"),
                cancel=stop,
                hash_progress=moved,
            )
            seen = load_index(index_path)
            index = rebase_scan(
                start,
                outcome.index,
                seen,
                hash_file=_hash,
                cancel=stop,
                progress=moved,
            )
            pictures, infos = None, None
            if not outcome.cancelled and not stop():
                infos = read_civitai_infos(
                    index,
                    cancel=stop,
                    progress=progress_for(sys.stderr, "Reading .civitai.info files (SHA-256)"),
                )
                index = infos.index
            if not outcome.cancelled and not stop():
                found = scan_pictures(
                    index,
                    _images_dir(settings, index_path),
                    cancel=stop,
                    progress=progress_for(sys.stderr, "Looking for pictures"),
                )
                index, pictures = (
                    found.index,
                    None if found.cancelled else len(found.index.pictures),
                )
            with _locked_index(settings) as path:  # changed again while the pictures were read?
                # another program may wait: no file is read here (only the known hashes count),
                # and a moved file not found this way is found by the next scan
                index = rebase_scan(seen, index, load_index(path), cancel=lambda: True)
                save_index(path, index)
    finally:
        clear_progress(sys.stderr)
    saved = dataclasses.replace(
        outcome,
        index=index,
        pictures=pictures,
        pictures_stopped=not outcome.cancelled and pictures is None,
        civitai_infos=None if infos is None or infos.cancelled else infos.read,
        infos_refused=() if infos is None else infos.refused,
    )
    print_lines(scan_lines(saved, len(runs_of(index))))
    print_lines(prune_images(index, index_path, settings))  # of the answers that left
    return EXIT_OK


def _list(args: argparse.Namespace) -> int:
    settings = load_settings(_settings_path())
    index = load_index(_index_path(settings))
    if args.missing:
        print_lines(pending_lines(index))
        return EXIT_OK
    query = LibraryQuery(
        text=args.search,
        lora_type=args.lora_type,
        blocks=args.blocks,
        file_format=args.file_format,
        folder=None if args.folder is None else _full(args.folder),
    )
    print_lines(list_lines(search(runs_of(index), query), any_files=bool(index.files)))
    return EXIT_OK


def _show(args: argparse.Namespace) -> int:
    settings = load_settings(_settings_path())
    index = load_index(_index_path(settings))
    path = _indexed(index, args.file)
    run = run_of(index, path)
    if run is None:
        raise not_in_library(path)
    facts = next(item for item in run.files if item.path == path)
    print_lines(show_lines(run, facts, file_record_of(index, path)))
    root, limit = images_root(_index_path(settings)), IMAGE_LEVELS[settings.civitai_image_limit]
    found = run_pictures(index, run, root, limit)
    print_lines([cover_line(run, found), *picture_lines(found, path)])
    print_lines(civitai_lines(civitai_of(index, facts.sha256)))
    return EXIT_OK


def _change(args: argparse.Namespace) -> DataChange:
    triggers: tuple[str, ...] | None | Keep
    if args.proposed_triggers:
        triggers = None
    elif args.triggers is not None:
        triggers = split_words(args.triggers)
    else:
        triggers = KEEP
    return DataChange(
        type=KEEP
        if args.lora_type is None
        else (None if args.lora_type == "none" else args.lora_type),
        triggers=triggers,
        tags=KEEP if args.tags is None else split_words(args.tags),
        note=KEEP if args.note is None else args.note,
    )


def _apply(
    index: LibraryIndex, path: Path, args: argparse.Namespace, extra: tuple[FoundPicture, ...]
) -> LibraryIndex:
    change = _change(args)
    if change != DataChange():
        edit = set_file_data if args.only_this_file else set_run_data
        index = edit(index, path, change, _hash)
    if args.chosen:
        index = choose_epoch(index, path, _hash)
    if args.no_chosen:
        index = clear_choice(index, path)
    if args.cover is not None:
        index = choose_cover(
            index, path, _indexed_picture(index, args.cover, extra), _hash, extra=extra
        )
    if args.no_cover:
        index = clear_cover(index, path)
    return index


def _nothing_to_set(args: argparse.Namespace) -> bool:
    choices = (args.chosen, args.no_chosen, args.cover is not None, args.no_cover)
    return _change(args) == DataChange() and not any(choices)


def _set(args: argparse.Namespace) -> int:
    if _nothing_to_set(args):
        print_lines([NOTHING_TO_CHANGE])
        return EXIT_OK
    settings = load_settings(_settings_path())
    try:
        with _locked_index(settings) as path:
            index = load_index(path)
            file = _indexed(index, args.file)
            limit = IMAGE_LEVELS[settings.civitai_image_limit]
            extra = file_civitai_pictures(index, file, images_root(path), limit)
            save_index(path, _apply(index, file, args, extra))
    except ValidationError as exc:
        print_error(
            f"These values cannot be kept ({validation_problems(exc)}). Use plain text without "
            "control characters, within the lengths the help gives",
            error=exc,
        )
        return EXIT_BAD_INPUT
    print_lines([SAVED])
    return EXIT_OK


def _forget(args: argparse.Namespace) -> int:
    settings = load_settings(_settings_path())
    if (args.place is None) != args.all:  # exactly one of the two
        print_error(FORGET_WHAT)
        return EXIT_BAD_INPUT
    place = None if args.place is None else _full(args.place)
    with _locked_index(settings) as path:
        changed, count = forget_pending(load_index(path), place)
        if count:
            save_index(path, changed)
    print_lines([forget_line(count)])
    return EXIT_OK


def _import_labels(args: argparse.Namespace) -> int:
    labels = read_labels(args.labels)
    settings = load_settings(_settings_path())
    start = load_index(_index_path(settings))
    hash_once = functools.cache(_hash)
    try:
        with _ctrl_c_stops() as stop:
            changed, report = import_labels(
                start,
                labels,
                hash_once,
                progress=progress_for(sys.stderr, "Reading files"),
                cancel=stop,
            )
    finally:
        clear_progress(sys.stderr)
    with _locked_index(settings) as path:
        current = load_index(path)
        if current != start:  # changed while the files were read: the same types, laid on it
            left = iter(range(report.typed))
            stopped = (lambda: next(left, None) is None) if report.cancelled else None
            changed, report = import_labels(current, labels, hash_once, cancel=stopped)
        save_index(path, changed)
    print_lines(import_lines(report, labels))
    return EXIT_OK


def _civitai_site(args: argparse.Namespace) -> int:
    path = _settings_path()
    settings = load_settings(path)
    if args.choice is not None:
        settings = with_civitai_sites(settings, args.choice)
        save_settings(path, settings)
    print_lines(site_choice_lines(settings.civitai_sites))
    return EXIT_OK


def _civitai_images(args: argparse.Namespace) -> int:
    path = _settings_path()
    settings = load_settings(path)
    changes = (args.choice, args.limit, args.adult)
    if changes != (None, None, None):
        on = None if args.choice is None else args.choice == "on"
        settings = with_civitai_images(settings, on=on, limit=args.limit, adult=args.adult)
        save_settings(path, settings)
    print_lines(image_state_lines(settings))
    if changes != (None, None, None):
        with _locked_index(settings) as index_path:
            print_lines(prune_images(load_index(index_path), index_path, settings))
    return EXIT_OK


def _looked_up_shas(index: LibraryIndex, paths: tuple[Path, ...]) -> tuple[str, ...]:
    wanted = set(paths)
    return tuple(
        item.sha256 for item in index.files if item.path in wanted and item.sha256 is not None
    )


def _civitai(args: argparse.Namespace) -> int:
    settings = load_settings(_settings_path())
    if settings.civitai_sites == "off":
        print_error(CIVITAI_OFF)
        return EXIT_BAD_INPUT
    if (args.file is None) != args.all:  # exactly one of the two
        print_error(GIVE_FILE_OR_ALL)
        return EXIT_BAD_INPUT
    index_path = _index_path(settings)
    start = load_index(index_path)
    path = None if args.file is None else _indexed(start, args.file)
    if path is not None and run_of(start, path) is None:
        raise not_in_library(path)
    targets = lookup_targets(start) if path is None else (path,)
    try:
        with _ctrl_c_stops() as stop:
            lookup = look_up(
                start,
                targets,
                sites_of(args.site or settings.civitai_sites),
                fetch=_fetch,
                hash_file=_hash,
                now_ns=time.time_ns,
                refresh=args.refresh,
                cancel=stop,
                progress=progress_for(sys.stderr, "Asking Civitai"),
                pause=_pause,
            )
    finally:
        clear_progress(sys.stderr)
    with _locked_index(settings) as index_path:
        index = with_lookup(load_index(index_path), lookup)
        save_index(index_path, index)
    print_lines(lookup_lines(lookup))
    if settings.civitai_images and not args.no_images and not (lookup.stopped or lookup.cancelled):
        with _ctrl_c_stops() as stop:
            shas = _looked_up_shas(index, targets)
            print_lines(download_images(index, index_path, settings, shas, stop))
        with _locked_index(settings) as index_path:  # as it is now: another program may save
            print_lines(prune_images(load_index(index_path), index_path, settings))
    if path is not None:
        facts = next((item for item in index.files if item.path == path), None)
        print_lines(civitai_lines(civitai_of(index, None if facts is None else facts.sha256)))
    return EXIT_OK


_ACTIONS: dict[str, Callable[[argparse.Namespace], int]] = {
    "folders": _folders,
    "scan": lambda args: _scan(),
    "list": _list,
    "show": _show,
    "set": _set,
    "forget": _forget,
    "import-labels": _import_labels,
    "civitai": _civitai,
    "civitai-site": _civitai_site,
    "civitai-images": _civitai_images,
}


def run_library(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    action = _ACTIONS.get(args.action) if args.action else None
    return guarded(lambda: _state() if action is None else action(args), cancelled=CANCELLED)
