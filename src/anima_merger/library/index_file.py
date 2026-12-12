"""`library.json`: the index of the LoRA Library in the data folder, read back as untrusted input.

It is plain indented JSON validated by `library.model`. A file that cannot be read, is too big,
is damaged or was written by a newer version of the app is an error that says what to do, and
`save_index` never writes over such a file (the user's own data are in it): the user renames it
to start again. The file is written to a partial file and renamed, private to the user (it lists
the user's folders and notes), and never through a link. Whoever changes the index holds
`index_lock` while it loads, changes and saves it: the window and a terminal may work together,
and the one that saves last would lose the notes the other has just written.
"""

import contextlib
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.file_lock import locked
from anima_merger.core.io import short_text
from anima_merger.core.messages import message_t
from anima_merger.core.safe_write import write_text_file
from anima_merger.i18n import N_
from anima_merger.library.model import INDEX_VERSION, MAX_FILES, LibraryIndex
from anima_merger.runtime.data_dir import (
    check_data_dir,
    chosen_data_dir,
    default_data_dir,
    read_limited_bytes,
)
from anima_merger.runtime.settings import Settings, validation_problems

INDEX_FILE_NAME: Final = "library.json"
INDEX_SUFFIX: Final = ".json"
MAX_INDEX_BYTES: Final = 256 * 1024 * 1024

_FILE_MODE = 0o600
_FIX = N_(
    "Fix the file by hand, or rename it to start the Library again (the app never overwrites "
    "a Library file it cannot read, because your own notes are in it)"
)


class LibraryIndexError(AnimaMergerError):
    """The Library file cannot be read or written; the message says why and what to do."""


class InvalidLibraryIndex(LibraryIndexError):
    """The Library file is damaged or has values the app does not accept."""


def library_file(data_dir: Path) -> Path:
    """Where the index of the Library is, in the data folder `data_dir`."""
    return data_dir / INDEX_FILE_NAME


def index_path_for(
    settings: Settings, platform: str, environ: Mapping[str, str], home: Path
) -> Path:
    """Where the index is for these settings (the data folder they choose, or the default)."""
    default = default_data_dir(platform, environ, home)
    return library_file(check_data_dir(chosen_data_dir(environ, settings.data_dir, default)))


def _read_text(path: Path) -> str | None:
    try:
        raw = read_limited_bytes(path, MAX_INDEX_BYTES)
    except NotADirectoryError:
        return None  # a file stands where a folder above it should be: said when writing
    except OSError as exc:
        problem = N_("the Library file could not be read ({reason})")
        advice = N_("Check that it is a regular file you may read")
        raise LibraryIndexError(
            message_t(path, problem, advice, reason=type(exc).__name__)
        ) from exc
    if raw is None:
        return None
    if len(raw) > MAX_INDEX_BYTES:
        problem = N_("the Library file is too big (over {limit} bytes), so it was not read")
        raise InvalidLibraryIndex(message_t(path, problem, _FIX, limit=MAX_INDEX_BYTES))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        problem = N_("the Library file is not valid UTF-8")
        raise InvalidLibraryIndex(message_t(path, problem, _FIX)) from exc


def _check_object(path: Path, text: str) -> None:
    """Raise unless `text` is a JSON object with a version this app reads."""
    try:
        data: Any = json.loads(text)
    except (ValueError, RecursionError) as exc:
        problem = N_("the Library file is not valid JSON ({reason})")
        reason = exc.msg if isinstance(exc, json.JSONDecodeError) else type(exc).__name__
        raise InvalidLibraryIndex(message_t(path, problem, _FIX, reason=reason)) from exc
    if not isinstance(data, dict):
        problem = N_("the Library file must be a JSON object, not {found}")
        raise InvalidLibraryIndex(message_t(path, problem, _FIX, found=short_text(data)))
    version = data.get("version")
    if version is None:
        raise InvalidLibraryIndex(message_t(path, N_("the Library file has no version"), _FIX))
    if isinstance(version, int) and not isinstance(version, bool) and version > INDEX_VERSION:
        raise LibraryIndexError(
            message_t(
                path,
                N_(
                    "the Library file has the version {version}, but this app reads up to "
                    "{supported}: it was written by a newer version of Anima Merger Studio"
                ),
                N_("Update the app, or rename the file to start the Library again"),
                version=version,
                supported=INDEX_VERSION,
            )
        )


def load_index(path: Path) -> LibraryIndex:
    """The index in `path`, or an empty one when the file does not exist."""
    text = _read_text(path)
    if text is None:
        return LibraryIndex()
    _check_object(path, text)
    try:
        return LibraryIndex.model_validate_json(text)
    except ValidationError as exc:
        problem = N_("the Library file is not valid ({problems})")
        raise InvalidLibraryIndex(
            message_t(path, problem, _FIX, problems=validation_problems(exc))
        ) from exc


def _checked_text(path: Path, index: LibraryIndex) -> str:
    """The JSON of `index`, read back the way `load_index` reads it.

    An index is built with `model_copy`, which does not validate: without this check a scan of
    too many files would be saved and then refused at every later start, with the user's data
    locked in it.
    """
    try:
        text = json.dumps(
            index.model_dump(mode="json"), indent=1, ensure_ascii=False, allow_nan=False
        )
        LibraryIndex.model_validate_json(text)
    except ValueError as exc:  # pydantic's ValidationError is a ValueError
        problems = validation_problems(exc) if isinstance(exc, ValidationError) else str(exc)
        raise LibraryIndexError(
            message_t(
                path,
                N_("the Library would not be valid ({problems}), so it was not saved"),
                N_(
                    "Remove from the Library a folder with very many files (the limit is "
                    "{limit} files), then scan again; the Library file was left as it was"
                ),
                problems=problems,
                limit=MAX_FILES,
            )
        ) from exc
    return text


@contextlib.contextmanager
def index_lock(path: Path) -> Iterator[None]:
    """Hold the Library file at `path` while the block loads, changes and saves it; another run
    of the app waits. Keep long work (reading many files) out of the block, and never take it
    twice: the second one would wait for ever."""
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(locked(path))
        except OSError as exc:  # the lock file, or its folder, could not be opened
            problem = N_("the Library file could not be locked for the change ({reason})")
            advice = N_("Check that the data folder is on a disk you may write")
            raise LibraryIndexError(
                message_t(path, problem, advice, reason=type(exc).__name__)
            ) from exc
        yield


def save_index(path: Path, index: LibraryIndex) -> Path:
    """Write `index` to `path` (a partial file, then a rename) and return the path.

    A file that is there and cannot be read as an index is never replaced: the error of
    `load_index` is raised instead.
    """
    load_index(path)
    if path.is_symlink():
        raise LibraryIndexError(
            message_t(
                path,
                N_("the Library file is a link, and the app does not write through links"),
                N_("Replace the link with a real file (a copy of the file it points to)"),
            )
        )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        problem = N_("the folder of the Library file could not be created ({reason})")
        advice = N_("Check that the data folder is on a disk you may write")
        raise LibraryIndexError(
            message_t(path, problem, advice, reason=type(exc).__name__)
        ) from exc
    text = _checked_text(path, index)
    return write_text_file(text + "\n", path, suffix=INDEX_SUFFIX, overwrite=True, mode=_FILE_MODE)
