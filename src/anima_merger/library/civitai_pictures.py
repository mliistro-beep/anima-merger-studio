"""The images of Civitai among the pictures of a training (M5r6): `run_pictures`.

An image saved by the app (`library.civitai_images`) shows the file whose SHA-256 Civitai
answered for: certain when the answer gave that SHA-256, probable otherwise. They come after the
pictures beside the files and before the samples, as the cover takes them. They are made when
shown, from the files on disk, and never kept in the index.

A picture of the index whose file is gone since the last Scan (deleted or moved) is left out too:
it could show only an empty thumbnail, and it must not become the automatic cover.
"""

from pathlib import Path

from anima_merger.library.civitai_images import found_answer, saved_images
from anima_merger.library.model import LibraryIndex, PictureFacts
from anima_merger.library.pictures_match import FoundPicture, pictures_of_run
from anima_merger.library.runs import Run, run_of


def _found(path: Path, file: Path, site: str, level: int, verified: bool) -> FoundPicture | None:
    try:
        stat = path.stat()
    except OSError:
        return None  # deleted meanwhile: not shown
    picture = PictureFacts(
        path=path,
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        kind="civitai",
        generator=f"civitai.{site}",
    )
    return FoundPicture(picture, file, "civitai" if verified else "civitai-probable", level)


def civitai_pictures(
    index: LibraryIndex, run: Run, root: Path, limit: int
) -> tuple[FoundPicture, ...]:
    """The images of Civitai saved for the files of `run`, up to the level `limit`."""
    found: list[FoundPicture] = []
    for item in run.files:
        answer = None if item.sha256 is None else found_answer(index, item.sha256)
        if answer is None:
            continue
        for saved in saved_images(root, index, item.sha256, limit):
            picture = _found(saved.path, item.path, saved.site, saved.level, answer.verified)
            if picture is not None:
                found.append(picture)
    return tuple(found)


def file_civitai_pictures(
    index: LibraryIndex, path: Path, root: Path, limit: int
) -> tuple[FoundPicture, ...]:
    """The images of Civitai of the training of the file at `path` (none when not indexed)."""
    run = run_of(index, path)
    return () if run is None else civitai_pictures(index, run, root, limit)


def _still_there(found: FoundPicture) -> bool:
    try:
        return found.picture.path.is_file()
    except OSError:
        return False  # a path the system refuses (too long, no permission): not shown


def run_pictures(index: LibraryIndex, run: Run, root: Path, limit: int) -> tuple[FoundPicture, ...]:
    """The pictures of `run` still on disk, its images of Civitai after those beside."""
    found = tuple(item for item in pictures_of_run(index, run) if _still_there(item))
    beside = tuple(item for item in found if item.picture.kind == "beside")
    rest = tuple(item for item in found if item.picture.kind != "beside")
    return (*beside, *civitai_pictures(index, run, root, limit), *rest)
