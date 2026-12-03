"""What the settings page does with the settings: edit them from text and list the linked models.

No Qt: the page only passes what the user typed and shows what comes back. Every error says what
is wrong and what to do (`SettingsError`, `DataDirError`), never a raw validation message.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from anima_merger.i18n import N_, t
from anima_merger.runtime.data_dir import (
    DATA_DIR_ENV,
    DataDirError,
    check_data_dir,
    chosen_data_dir,
    default_data_dir,
)
from anima_merger.runtime.data_dir_access import check_config_dir_access, check_data_dir_access
from anima_merger.runtime.images_dir import unusable_reason
from anima_merger.runtime.model_catalog import CATALOG, CatalogModel
from anima_merger.runtime.model_check import ModelState, file_facts, model_state
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import (
    MAX_GPU_INDEX,
    Settings,
    SettingsError,
    load_settings,
    save_settings,
)

_LABELS = {
    "data_dir": N_("Data folder"),
    "images_dir": N_("Images folder"),
    "gpu_index": N_("Graphics card"),
    "explanation_language": N_("Language"),
}
_ADVICE = {
    "data_dir": N_("Give the full path of a folder, for example /big/disk/anima-merger-studio"),
    "images_dir": N_("Give the full path of a folder, or leave it empty for the default"),
    "gpu_index": N_("Use a number between 0 and {max_index}, or choose Automatic"),
    "explanation_language": N_("Choose Italian, English or Automatic"),
}
_MODEL_ADVICE = {
    ModelState.READY: "",
    ModelState.RECHECK: N_(
        "The file is not the one that was checked. Press Runtime and models, then Verify, to "
        "check it again"
    ),
    ModelState.FILE_GONE: N_(
        "The file is no longer where it was linked. Press Runtime and models to choose it again "
        "or another copy"
    ),
    ModelState.MISSING: N_(
        "Not linked yet. The previews need it: press Runtime and models to choose a copy you "
        "have, or to download it"
    ),
}


@dataclass(frozen=True)
class ModelRow:
    """One model of the catalog as the settings page shows it."""

    key: str
    label: str
    state: ModelState
    path: Path | None
    advice: str  # what to do; empty when the model is ready


class ImagesFolderRefused(SettingsError):
    """Images cannot be saved in the folder typed: choosing another one is the only way."""


def edit_settings(
    settings: Settings,
    *,
    data_dir: str,
    images_dir: str,
    gpu_index: int | None,
    explanation_language: str | None,
) -> Settings:
    """`settings` with the four choices of the page. Folder fields are the text typed: blank
    means none. The data folder must be usable, the images folder must not be a file."""
    try:
        edited = Settings.model_validate(
            {
                **settings.model_dump(),
                "data_dir": _path_or_none(data_dir),
                "images_dir": _path_or_none(images_dir),
                "gpu_index": gpu_index,
                "explanation_language": explanation_language,
            }
        )
    except ValidationError as exc:
        first = exc.errors(include_input=False)[0]
        field = str(first["loc"][0])
        problem = str(first["msg"]).removeprefix("Value error, ")
        raise SettingsError(
            t(
                "{field}: {problem}. {advice}",
                field=t(_LABELS[field]) if field in _LABELS else field,
                problem=problem,
                advice=t(_ADVICE[field], max_index=MAX_GPU_INDEX)
                if field in _ADVICE
                else t("Fix the value"),
            )
        ) from exc
    if edited.data_dir is not None and edited.data_dir != settings.data_dir:
        check_data_dir(edited.data_dir)
    if edited.images_dir is not None and _exists_but_not_folder(edited.images_dir):
        raise ImagesFolderRefused(
            t(
                "Images folder: {path}: this is not a folder, so images cannot be saved in it. "
                "Give the full path of a folder, or leave it empty for the default",
                path=repr(str(edited.images_dir)),
            )
        )
    if edited.images_dir is not None and edited.images_dir != settings.images_dir:
        _check_images_dir(edited.images_dir)  # the saved one may be on a disk not connected now
    return edited


def _check_images_dir(folder: Path) -> None:
    code = unusable_reason(folder)
    if code is None:
        return
    values = {"path": repr(str(folder)), "reason": os.strerror(code)}
    if os.path.isdir(folder):
        raise ImagesFolderRefused(
            t(
                "Images folder: {path}: images cannot be saved in this folder ({reason}). It was "
                "not saved and the folder of before stays in use. Choose a folder you can write in",
                **values,
            )
        )
    raise ImagesFolderRefused(
        t(
            "Images folder: {path}: this folder is not there and cannot be made ({reason}). It "
            "was not saved and the folder of before stays in use. Choose a folder inside one you "
            "can write in, for example your home folder",
            **values,
        )
    )


@dataclass(frozen=True)
class SavedEdits:
    """What `save_edits` wrote and what the user should be told about it."""

    settings: Settings  # as written
    data_dir_changed: bool
    warnings: tuple[str, ...]  # about the new data folder; empty when it did not change


def save_edits(
    settings_path: Path,
    *,
    data_dir: str,
    images_dir: str,
    gpu_index: int | None,
    explanation_language: str | None,
) -> SavedEdits:
    """Apply the four choices of the page to the settings file as it is now (so a link made
    meanwhile with `models link` is kept) and write it.

    A data folder that changed gets the same checks as `anima-merger setup --data-dir`, and is
    saved only after they pass. Nothing is written when anything is wrong: SettingsError for a
    file that cannot be read or a wrong value, DataDirError for a folder that cannot be used.
    """
    current = load_settings(settings_path)
    edited = edit_settings(
        current,
        data_dir=data_dir,
        images_dir=images_dir,
        gpu_index=gpu_index,
        explanation_language=explanation_language,
    )
    changed = edited.data_dir != current.data_dir
    warnings: tuple[str, ...] = ()
    if changed and edited.data_dir is not None:
        warnings = _check_new_data_dir(edited.data_dir, settings_path)
    save_settings(settings_path, edited)
    return SavedEdits(edited, changed, warnings)


def save_images_dir(settings_path: Path, images_dir: str) -> SavedEdits:
    """Save the images folder alone; the other choices stay as they are in the file."""
    current = load_settings(settings_path)
    return save_edits(
        settings_path,
        data_dir="" if current.data_dir is None else str(current.data_dir),
        images_dir=images_dir,
        gpu_index=current.gpu_index,
        explanation_language=current.explanation_language,
    )


def settings_warnings(settings_path: Path) -> tuple[str, ...]:
    """Warnings about the place of the settings file (who may write in its folder)."""
    return check_config_dir_access(settings_path.parent)


def _check_new_data_dir(data_dir: Path, settings_path: Path) -> tuple[str, ...]:
    if data_dir == settings_path.parent:
        raise DataDirError(
            t(
                "{path}: this is the folder of the settings file, which cannot also be the data "
                "folder. Choose another folder, for example a new one",
                path=repr(str(data_dir)),
            )
        )
    # The folder itself may be a link, as with `setup --data-dir`: what the app runs inside it
    # (venv, sd-scripts, markers, logs) must not be, and check_data_dir_access refuses that.
    return check_data_dir_access(RuntimePaths(data_dir))


def linked_model_rows(
    settings: Settings, catalog: tuple[CatalogModel, ...] = CATALOG
) -> tuple[ModelRow, ...]:
    """The models of `catalog` with their state: nothing is read from the files but their size
    and modification time."""
    rows = []
    for model in catalog:
        link = settings.linked_model(model.key)
        facts = None if link is None else file_facts(link.path)
        state = model_state(model, link, facts)
        path = None if link is None else link.path
        rows.append(ModelRow(model.key, model.label, state, path, _advice_text(state)))
    return tuple(rows)


def _advice_text(state: ModelState) -> str:
    return t(_MODEL_ADVICE[state])  # nothing to say (an empty text) stays empty


def _path_or_none(text: str) -> str | None:
    stripped = text.strip()
    return stripped or None


def _exists_but_not_folder(path: Path) -> bool:
    return os.path.lexists(path) and not os.path.isdir(path)


def describe_data_dir(
    settings: Settings, platform: str, environment: Mapping[str, str], home: Path
) -> str:
    """A sentence saying which data folder the app uses now, and why."""
    default = default_data_dir(platform, environment, home)
    try:
        chosen = chosen_data_dir(environment, settings.data_dir, default)
    except DataDirError as exc:
        return str(exc)
    if environment.get(DATA_DIR_ENV):
        return t(
            "In use now: {path}, from the variable {variable}. The variable wins "
            "over the folder saved here: unset it to use the saved one.",
            path=repr(str(chosen)),
            variable=DATA_DIR_ENV,
        )
    if settings.data_dir is not None:
        return t("In use now: {path} (from the settings).", path=repr(str(chosen)))
    return t("In use now: {path} (the default folder).", path=repr(str(chosen)))
