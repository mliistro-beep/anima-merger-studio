"""Files the user adds to the History: models and pictures made before it, or by other programs.

No command runs. A `.safetensors` file is added only when it holds a recipe of this app: the
recipe says the operation (merge, bake, lora-merge, lora-resize, extract, compat-fix) and the
sources by name with their SHA-256. A PNG is added when it holds the settings of this app or the
`parameters` of A1111 / Forge (`png_settings`): it is a `generate` entry. The sources are those
found on disk (`named_files`: the files the app knows, then the folder of the file added); one
not found is left out. A source keeps a SHA-256 only when a known file matched it by hash: a
file found by its name alone may be another file, so the hash the recipe names is not given to
it. The entry is `origin="added"`: its start is the time of the file, its duration is not known
(0), its command line is only the command, and it is finished.

A file that is in the History already (the same file, links followed, and the same size as a
file an entry wrote or added) is not added again; a file changed since (another size) is. Each
file gets its own outcome, so a refused file does not stop the others.
"""

import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from pydantic import ValidationError

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import read_header
from anima_merger.core.recipe import Recipe, RecipeError, read_any_recipe
from anima_merger.core.recipe_bake import BakeRecipe
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
from anima_merger.core.recipe_lora_fix import LoraFixRecipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.history.journal import append_entry, load_journal
from anima_merger.history.model import (
    MAX_SOURCES,
    HistoryEntry,
    HistoryFile,
    HistorySource,
    new_entry_id,
)
from anima_merger.history.record import hashes_by_name, storable_path
from anima_merger.i18n import t
from anima_merger.library.named_files import KnownFile, find_named
from anima_merger.library.png_text import read_png_texts
from anima_merger.preview.png_settings import picture_settings
from anima_merger.preview.png_settings_model import NamedFile, PictureSettings

MODEL_SUFFIX: Final = ".safetensors"
PICTURE_SUFFIX: Final = ".png"
GENERATE: Final = "generate"

type AddStatus = Literal["added", "already", "refused"]
type AnyRecipe = Recipe | BakeRecipe | LoraMergeRecipe | LoraExtractRecipe | LoraFixRecipe


class FileNotAddable(AnimaMergerError):
    """The file cannot be added to the History; the message says why and what to do."""


@dataclass(frozen=True)
class AddOutcome:
    """What happened to one file: added (with its entry), already there, or refused (why)."""

    path: Path
    status: AddStatus
    entry: HistoryEntry | None = None
    text: str = ""


def command_of(recipe: AnyRecipe) -> str:
    """The command of the operation that made a file with `recipe`."""
    if isinstance(recipe, Recipe):
        return "merge"
    if isinstance(recipe, BakeRecipe):
        return "bake"
    if isinstance(recipe, LoraMergeRecipe):
        return "lora-resize" if recipe.operation == "lora_resize" else "lora-merge"
    if isinstance(recipe, LoraExtractRecipe):
        return "extract"
    return "compat-fix"


def _refused(path: Path, reason: str) -> FileNotAddable:
    return FileNotAddable(t("{path}: {reason}", path=str(path), reason=reason))


def _recipe_of(path: Path) -> AnyRecipe:
    try:
        recipe = read_any_recipe(read_header(path))
    except RecipeError as error:
        raise _refused(path, t("its recipe cannot be read ({error})", error=str(error))) from error
    except (AnimaMergerError, OSError) as error:
        raise _refused(path, t("it cannot be read ({error})", error=str(error))) from error
    if recipe is None:
        raise _refused(
            path,
            t(
                "it holds no recipe of this app (a model downloaded or made by another program), "
                "so the History cannot say how it was made. Analysis shows what it holds"
            ),
        )
    return recipe


def _sources(
    wanted: Iterable[NamedFile], known: Sequence[KnownFile], folder: Path
) -> tuple[HistorySource, ...]:
    found: dict[Path, HistorySource] = {}
    for file in wanted:
        hit = find_named(file, known, (folder,))
        if hit is not None and storable_path(hit.path) and hit.path not in found:
            found[hit.path] = HistorySource(path=hit.path, sha256=hit.sha256)
    return tuple(found.values())[:MAX_SOURCES]


def _model_sources(recipe: AnyRecipe) -> tuple[NamedFile, ...]:
    data = json.loads(recipe.to_json())
    named = hashes_by_name([data])
    names = _file_names(data)
    return tuple(NamedFile(name, sha256=named.get(name)) for name in names)


def _file_names(data: object) -> list[str]:
    """Every `file_name` of the recipe, once each, in order."""
    found: dict[str, None] = {}
    if isinstance(data, dict):
        name = data.get("file_name")
        if isinstance(name, str):
            found[name] = None
        for value in data.values():
            found.update(dict.fromkeys(_file_names(value)))
    elif isinstance(data, list):
        for value in data:
            found.update(dict.fromkeys(_file_names(value)))
    return list(found)


def _picture_sources(settings: PictureSettings) -> tuple[NamedFile, ...]:
    files = [lora.file for lora in settings.loras]
    if settings.merge is not None:
        files = [*settings.merge.sources, *files]
    if settings.checkpoint is not None:
        files = [settings.checkpoint, *files]
    return tuple(files)


def _picture_of(path: Path) -> PictureSettings:
    try:
        settings = picture_settings(read_png_texts(path))
    except OSError as error:
        raise _refused(path, t("it cannot be read ({error})", error=str(error))) from error
    if settings is None:
        raise _refused(
            path,
            t(
                "it holds no settings of this app or of A1111 / Forge, so the History cannot "
                "say how it was made"
            ),
        )
    return settings


def _file_facts(path: Path) -> os.stat_result:
    try:
        if not path.is_file():
            raise _refused(path, t("it is not a file (it is gone, or it is a folder)"))
        return path.stat()
    except OSError as error:
        raise _refused(path, t("it is not a file ({error})", error=str(error))) from error


def _command_and_sources(path: Path) -> tuple[str, tuple[NamedFile, ...]]:
    if path.suffix.lower() == MODEL_SUFFIX:
        recipe = _recipe_of(path)
        return command_of(recipe), _model_sources(recipe)
    return GENERATE, _picture_sources(_picture_of(path))


def entry_for_file(path: Path, *, known: Sequence[KnownFile], app_version: str) -> HistoryEntry:
    """The entry of the file at `path` (made absolute); FileNotAddable when it cannot be added."""
    path = Path(os.path.abspath(path))
    if path.suffix.lower() not in (MODEL_SUFFIX, PICTURE_SUFFIX):
        raise _refused(path, t("only .safetensors models and .png pictures can be added"))
    if not storable_path(path):
        raise _refused(path, t("its path has control or invisible characters, or is too long"))
    facts = _file_facts(path)
    command, wanted = _command_and_sources(path)
    try:
        return HistoryEntry(
            id=new_entry_id(),
            command=command,
            args=(command,),
            cwd=path.parent,
            started=datetime.fromtimestamp(facts.st_mtime, UTC),
            duration_s=0.0,
            outcome="finished",
            exit_code=0,
            outputs=(HistoryFile(path=path, size=facts.st_size),),
            sources=_sources(wanted, known, path.parent),
            app_version=app_version,
            origin="added",
        )
    except (ValidationError, OverflowError, OSError, ValueError) as error:
        raise _refused(path, t("its facts cannot be stored ({error})", error=str(error))) from error


def _same_file_key(path: Path, size: int | None) -> tuple[Path, int | None]:
    """The path with its links followed (the same file under another name counts once)."""
    try:
        return path.resolve(), size
    except (OSError, RuntimeError):  # a link loop, or a folder that cannot be read
        return path, size


def _listed(entries: Iterable[HistoryEntry]) -> set[tuple[Path, int | None]]:
    return {
        _same_file_key(output.path, output.size) for entry in entries for output in entry.outputs
    }


def add_files(
    journal: Path, paths: Iterable[Path], *, known: Sequence[KnownFile], app_version: str
) -> tuple[AddOutcome, ...]:
    """Add each file of `paths` to the journal at `journal`. HistoryJournalError (from the
    journal) stops at the first file that could not be written: the files before it are in."""
    listed = _listed(load_journal(journal).entries)
    outcomes: list[AddOutcome] = []
    for given in paths:
        path = Path(os.path.abspath(given))
        try:
            made = entry_for_file(path, known=known, app_version=app_version)
        except FileNotAddable as refused:
            outcomes.append(AddOutcome(path, "refused", text=str(refused)))
            continue
        key = _same_file_key(made.outputs[0].path, made.outputs[0].size)
        if key in listed:
            outcomes.append(AddOutcome(path, "already"))
            continue
        append_entry(journal, made)
        listed.add(key)
        outcomes.append(AddOutcome(path, "added", entry=made))
    return tuple(outcomes)
