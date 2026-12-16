"""Downloading and deleting the images of Civitai (M5r6; what is wanted: `civitai_images`).

`fetch_images` downloads, for the files looked up, the wanted images not saved yet: each is
read up to `MAX_IMAGE_BYTES` (`civitai_client.fetch_bytes`: https to Civitai only), kept only
when its content is a PNG, JPEG or WebP picture, written to `<name>.partial` and renamed when
complete (nothing is left when the write fails). A failed connection or too many requests
stop (what was saved is kept); an image refused, too large or too slow, or that is not a
picture, is a problem of that image only.

`prune_images` deletes what is no longer wanted: the folder of a file without an answer that
found it, and the images above the limit or replaced by another image at their place. Only
files with names written by the app are deleted; links are removed, never followed; an entry
that cannot be removed is counted and skipped; a recent `.partial` (a download that runs) stays.
"""

import contextlib
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.i18n import t
from anima_merger.library.civitai_client import CivitaiError, CivitaiItemError
from anima_merger.library.civitai_images import (
    found_answer,
    image_kind,
    image_name,
    images_dir_of,
    parse_image_name,
    saved_path,
    sized_url,
    url_mark,
    wanted_images,
)
from anima_merger.library.model import CivitaiFacts, CivitaiImage, LibraryIndex

FetchBytesFn = Callable[[str], bytes | None]
_PARTIAL: Final = ".partial"
# A `.partial` file younger than this may be written by a download that runs: it is left alone
STALE_PARTIAL_SECONDS: Final = 600
_SHA256_CHARS: Final = frozenset("0123456789abcdef")
_SHA256_LENGTH: Final = 64


@dataclass(frozen=True)
class ImagesOutcome:
    saved: int = 0
    problems: tuple[str, ...] = ()  # one line per image that could not be used
    stopped: bool = False  # a request failed: the images after it were not asked
    cancelled: bool = False


@dataclass
class _Fetching:
    """The work of one call (local to `fetch_images`)."""

    fetch: FetchBytesFn
    pause: Callable[[], None] | None
    saved: int = 0
    requests: int = 0
    problems: list[str] = field(default_factory=list)

    def ask(self, url: str) -> bytes | None:
        if self.requests and self.pause is not None:
            self.pause()
        self.requests += 1
        return self.fetch(url)


_WRITE_FLAGS: Final = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
_FILE_MODE: Final = 0o600


def _write(folder: Path, name: str, data: bytes) -> None:
    """`data` into `folder/name`, through `name.partial`; nothing is left when it fails."""
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / (name + _PARTIAL)
    try:
        handle = os.open(partial, _WRITE_FLAGS, _FILE_MODE)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(handle, view) :]
        finally:
            os.close(handle)
        os.replace(partial, folder / name)
    except BaseException:
        with contextlib.suppress(OSError):  # the write already failed: its error is raised
            partial.unlink(missing_ok=True)
        raise


def _one(
    work: _Fetching, folder: Path, answer: CivitaiFacts, position: int, image: CivitaiImage
) -> None:
    """Download one image; CivitaiError goes up (the download stops)."""
    data = work.ask(sized_url(image))
    where = f"civitai.{answer.site}, {position + 1}"
    if data is None:
        return  # the site removed it: nothing to say, the next search may find others
    kind = image_kind(data)
    if kind is None:
        work.problems.append(
            t("image {where}: not a PNG, JPEG or WebP picture, so it was not kept", where=where)
        )
        return
    try:
        _write(folder, image_name(answer.site, position, image, kind), data)
    except OSError as exc:
        work.problems.append(
            t(
                "image {where}: it could not be saved ({error})",
                where=where,
                error=exc.strerror or exc,
            )
        )
        return
    work.saved += 1


def _missing(
    index: LibraryIndex, shas: Iterable[str], root: Path, limit: int
) -> list[tuple[Path, CivitaiFacts, int, CivitaiImage]]:
    todo = []
    for sha256 in dict.fromkeys(shas):
        answer = found_answer(index, sha256)
        if answer is None:
            continue
        folder = images_dir_of(root, sha256)
        for position, image in wanted_images(answer, limit):
            if saved_path(folder, answer.site, position, image) is None:
                todo.append((folder, answer, position, image))
    return todo


def fetch_images(
    index: LibraryIndex,
    shas: Iterable[str],
    root: Path,
    limit: int,
    *,
    fetch: FetchBytesFn,
    cancel: CancelFn | None = None,
    progress: ProgressFn | None = None,
    pause: Callable[[], None] | None = None,
) -> ImagesOutcome:
    """Download the wanted images of the files with these SHA-256 (see the module text)."""
    todo = _missing(index, shas, root, limit)
    work = _Fetching(fetch, pause)
    for done, (folder, answer, position, image) in enumerate(todo, start=1):
        if cancel is not None and cancel():
            return ImagesOutcome(work.saved, tuple(work.problems), cancelled=True)
        try:
            _one(work, folder, answer, position, image)
        except CivitaiItemError as exc:
            work.problems.append(str(exc))
        except CivitaiError as exc:
            work.problems.append(str(exc))
            return ImagesOutcome(work.saved, tuple(work.problems), stopped=True)
        if progress is not None:
            progress(done, len(todo))
    return ImagesOutcome(work.saved, tuple(work.problems))


def _is_sha256(name: str) -> bool:
    return len(name) == _SHA256_LENGTH and set(name) <= _SHA256_CHARS


@dataclass(frozen=True)
class PruneOutcome:
    removed: int = 0
    failed: int = 0  # entries that could not be removed (permissions): kept, said by the caller


def _kept_names(index: LibraryIndex, sha256: str, limit: int) -> set[tuple[str, int, str]]:
    answer = found_answer(index, sha256)
    if answer is None:
        return set()
    return {
        (answer.site, position, url_mark(image.url))
        for position, image in wanted_images(answer, limit)
    }


def _unwanted(entry: os.DirEntry[str], kept: set[tuple[str, int, str]], now: float) -> bool:
    if not (entry.is_symlink() or entry.is_file(follow_symlinks=False)):
        return False  # a folder or a device with such a name: not written by the app
    parsed = parse_image_name(entry.name.removesuffix(_PARTIAL))
    if parsed is None:
        return False
    if entry.name.endswith(_PARTIAL):
        return now - entry.stat(follow_symlinks=False).st_mtime > STALE_PARTIAL_SECONDS
    return parsed not in kept


def _prune_folder(folder: Path, kept: set[tuple[str, int, str]]) -> PruneOutcome:
    removed = failed = 0
    now = time.time()
    with os.scandir(folder) as entries:
        unwanted = [entry.path for entry in entries if _unwanted(entry, kept, now)]
    for path in unwanted:
        try:
            os.unlink(path)  # a link is removed itself, never what it points to
            removed += 1
        except OSError:
            failed += 1
    if not kept:
        with contextlib.suppress(OSError):  # files the app did not write stay, and their folder
            folder.rmdir()
    return PruneOutcome(removed, failed)


def prune_images(index: LibraryIndex, root: Path, limit: int) -> PruneOutcome:
    """Delete the images no longer wanted (see the module text)."""
    if not root.is_dir():
        return PruneOutcome()
    with os.scandir(root) as entries:
        folders = [e for e in entries if _is_sha256(e.name) and e.is_dir(follow_symlinks=False)]
    removed = failed = 0
    for entry in folders:
        outcome = _prune_folder(Path(entry.path), _kept_names(index, entry.name, limit))
        removed, failed = removed + outcome.removed, failed + outcome.failed
    return PruneOutcome(removed, failed)
