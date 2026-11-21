"""Checks that a file the user points to is a model of the catalog, and that a saved link holds.

`verify_model_file` compares the size first, so a wrong file of several GB is refused at once,
then computes the SHA-256 in chunks (progress, cancel). The file is only read. What it returns
is the link to save in the settings: the path, with the size and the modification time the file
had when its content was checked.

Later the link is trusted without hashing again while the file keeps that size and that time
(`model_state`): a file that changed must be checked again, and that is done only when the user
asks, because it reads the whole file.
"""

import enum
import os
import stat
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.messages import message
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.runtime.settings import MODEL_SUFFIX, LinkedModel

_OTHER_FILE = "Give the file of this model as it was published, or download it again"


class ModelFileError(AnimaMergerError):
    """The file cannot be used as the model; the message says why and what to do."""


class ModelState(enum.Enum):
    """What the app knows about a model of the catalog."""

    READY = "ready"  # linked, and the file is as it was when it was checked
    RECHECK = "recheck"  # linked, but the file (or the link) is not the one that was checked
    FILE_GONE = "file_gone"  # linked, but there is no file at that path any more
    MISSING = "missing"  # not linked


@dataclass(frozen=True)
class FileFacts:
    """What tells a file apart from the one that was checked, without reading it."""

    size: int
    mtime_ns: int


def file_facts(path: Path) -> FileFacts | None:
    """Size and modification time of the regular file at `path` (links are followed), or None
    when there is none, or it cannot be looked at."""
    try:
        info = os.stat(path)
    except (OSError, ValueError):
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return FileFacts(info.st_size, info.st_mtime_ns)


def model_state(
    model: CatalogModel, link: LinkedModel | None, facts: FileFacts | None
) -> ModelState:
    """The state of `model` given its saved link and the facts of the linked file now."""
    if link is None:
        return ModelState.MISSING
    if facts is None:
        return ModelState.FILE_GONE
    same_file = facts == FileFacts(link.size, link.mtime_ns)
    same_model = (link.size, link.sha256) == (model.size, model.sha256)
    return ModelState.READY if same_file and same_model else ModelState.RECHECK


def model_link(model: CatalogModel, path: Path, facts: FileFacts) -> LinkedModel:
    """The link to save for the file at `path`, whose content was checked when it had `facts`;
    ModelFileError when the path cannot be kept in the settings."""
    try:
        return LinkedModel(
            key=model.key,
            path=path,
            size=facts.size,
            sha256=model.sha256,
            mtime_ns=facts.mtime_ns,
        )
    except ValidationError as exc:
        problems = "; ".join(str(item["msg"]) for item in exc.errors(include_input=False))
        problem = f"this path cannot be saved in the settings ({problems})"
        raise ModelFileError(message(path, problem, "Move or rename the file")) from exc


def check_model_candidate(model: CatalogModel, path: Path) -> tuple[Path, FileFacts]:
    """The full path of `path` and the facts of its file when it can be `model` without reading
    it: a `.safetensors` regular file of the right size. ModelFileError, saying why, otherwise.
    The window asks this before it starts the long check, so a wrong file is refused at once."""
    path = Path(os.path.abspath(path))
    if path.suffix.lower() != MODEL_SUFFIX:
        problem = f"this is not a {MODEL_SUFFIX} file, the only kind of model file the app reads"
        raise ModelFileError(message(path, problem, f"Give the {MODEL_SUFFIX} file of the model"))
    before = file_facts(path)
    if before is None:
        problem = "the file was not found, or it is not a regular file"
        raise ModelFileError(message(path, problem, "Check the path and the spelling of the name"))
    if before.size != model.size:
        problem = (
            f"this is not the {model.label}: the file has {before.size} bytes, the model has "
            f"{model.size} bytes"
        )
        raise ModelFileError(message(path, problem, _OTHER_FILE))
    return path, before


def verify_model_file(
    model: CatalogModel,
    path: Path,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> LinkedModel:
    """Check that the file at `path` is `model` and return the link to save.

    ModelFileError when it is not; `Cancelled` when `cancel()` says so; `HashError` or
    `FileChanged` when the file cannot be read to the end or changes meanwhile.
    """
    path, before = check_model_candidate(model, path)
    link = model_link(model, path, before)
    digest = sha256_of_file(path, expected_size=model.size, progress=progress, cancel=cancel)
    if digest != model.sha256:
        problem = (
            f"this is not the {model.label} the app expects: the size is right but the content "
            "is not (SHA-256), so it is another version of the model, or it is damaged"
        )
        raise ModelFileError(message(path, problem, _OTHER_FILE))
    if file_facts(path) != before:
        raise FileChanged(path)
    return link
