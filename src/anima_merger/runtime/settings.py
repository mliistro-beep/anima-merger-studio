"""The settings file: what the user chose, read back as untrusted input.

`settings.json` (in the config folder, see runtime/data_dir.py) holds the data folder, the model
files the user linked instead of downloading them, the GPU, the folder of the images and the
language of the explanations. It is
plain indented JSON, so it can be read and fixed by hand.

A file that cannot be read or is not valid is an error that says what is wrong: the app never
replaces it with the defaults, and `save_settings` refuses to write over it.
"""

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Annotated, Any, Final, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainValidator,
    ValidationError,
    field_validator,
    model_validator,
)

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.core.io import short_text
from anima_merger.core.messages import message
from anima_merger.core.safe_write import write_text_file
from anima_merger.runtime.data_dir import MAX_PATH_CHARS, MAX_SETTINGS_BYTES, read_settings_bytes
from anima_merger.runtime.language import Language

SETTINGS_VERSION: Final = 1
SETTINGS_SUFFIX: Final = ".json"
MAX_LINKED_MODELS: Final = 64
MAX_GPU_INDEX: Final = 63
MODEL_SUFFIX: Final = ".safetensors"

_CONFIG_FOLDER_MODE = 0o700  # the XDG specification asks for it
_SETTINGS_FILE_MODE = 0o600  # the file names folders and files of the user: private
_MAX_SHOWN_PROBLEMS = 3
_MAX_PROBLEM_CHARS = 600
_MODEL_KEY = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FIX = (
    "Fix the file by hand, or rename it to start again from the default settings "
    "(the app never overwrites a settings file it cannot read)"
)


class SettingsError(AnimaMergerError):
    """The settings file cannot be read or written; the message says why and what to do."""


class InvalidSettings(SettingsError):
    """The settings file is damaged or has values the app does not accept."""


class UnsupportedSettingsVersion(SettingsError):
    """The settings file was written by a newer version of the app."""


def _absolute_path(value: object) -> Path:
    if isinstance(value, Path):
        value = str(value)
    if not isinstance(value, str):
        raise ValueError("it must be text, the full path of a folder or file")
    if not 1 <= len(value) <= MAX_PATH_CHARS:
        raise ValueError(f"it must have 1 to {MAX_PATH_CHARS} characters")
    if any(unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in value):
        raise ValueError("it has control or invisible characters")
    if not Path(value).is_absolute():
        raise ValueError("it must be a full path, not a relative one")
    return Path(os.path.normpath(value))


AbsolutePath = Annotated[Path, PlainValidator(_absolute_path)]


class LinkedModel(BaseModel):
    """A model file the user already has, used from where it is.

    The link is trusted only while the file keeps the size and the modification time it had when
    its SHA-256 was checked.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    key: str
    path: AbsolutePath
    size: int = Field(ge=0)
    sha256: str
    mtime_ns: int = Field(ge=0)

    @field_validator("key")
    @classmethod
    def _known_shape(cls, value: str) -> str:
        if _MODEL_KEY.fullmatch(value) is None:
            raise ValueError("it must be 1 to 64 lowercase letters, digits, '_', '.' or '-'")
        return value

    @field_validator("path")
    @classmethod
    def _safetensors_only(cls, value: Path) -> Path:
        if value.suffix.lower() != MODEL_SUFFIX:
            raise ValueError(f"it must be a {MODEL_SUFFIX} file")
        return value

    @field_validator("sha256")
    @classmethod
    def _hex_digest(cls, value: str) -> str:
        if _SHA256.fullmatch(value) is None:
            raise ValueError("it must be 64 lowercase hexadecimal digits")
        return value


class Settings(BaseModel):
    """What the user chose; every field has a default that chooses nothing."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    version: int = SETTINGS_VERSION
    data_dir: AbsolutePath | None = None
    linked_models: tuple[LinkedModel, ...] = Field(default=(), max_length=MAX_LINKED_MODELS)
    gpu_index: int | None = Field(default=None, ge=0, le=MAX_GPU_INDEX)
    images_dir: AbsolutePath | None = None
    # None: follow the language of the system. A field added after version 1 with a default, so
    # a file written before it is still valid as it is (no version bump).
    explanation_language: Language | None = None

    @field_validator("version")
    @classmethod
    def _known_version(cls, value: int) -> int:
        if value != SETTINGS_VERSION:
            raise ValueError(f"it must be {SETTINGS_VERSION}")
        return value

    @model_validator(mode="after")
    def _one_link_per_model(self) -> Self:
        seen: set[str] = set()
        for model in self.linked_models:
            if model.key in seen:
                raise ValueError(f"the model {model.key!r} is linked more than once")
            seen.add(model.key)
        return self

    def linked_model(self, key: str) -> LinkedModel | None:
        """The link the user saved for the model `key`, or None."""
        return next((model for model in self.linked_models if model.key == key), None)


def with_data_dir(settings: Settings, data_dir: Path) -> Settings:
    """`settings` with another data folder, validated like one read from the file."""
    try:
        return Settings.model_validate({**settings.model_dump(), "data_dir": data_dir})
    except ValidationError as exc:
        raise SettingsError(
            f"{str(data_dir)!r}: this cannot be the data folder ({_problems(exc)}). "
            "Give the path of a folder"
        ) from exc


def with_linked_model(settings: Settings, link: LinkedModel) -> Settings:
    """`settings` with `link` in place of the link of the same model, or added after the others."""
    if settings.linked_model(link.key) is not None:
        links = tuple(link if old.key == link.key else old for old in settings.linked_models)
    else:
        links = (*settings.linked_models, link)
    if len(links) > MAX_LINKED_MODELS:
        raise SettingsError(
            f"the settings already have {MAX_LINKED_MODELS} linked models, the most the app "
            "keeps. Remove one you do not use (anima-merger models unlink NAME)"
        )
    return Settings.model_validate({**dict(settings), "linked_models": links})


def without_linked_model(settings: Settings, key: str) -> Settings:
    """`settings` without the link of the model `key` (unchanged when there is none)."""
    links = tuple(model for model in settings.linked_models if model.key != key)
    return Settings.model_validate({**dict(settings), "linked_models": links})


def _problems(error: ValidationError) -> str:
    """The first problems with their place, and the count of the others; bounded in size."""
    found = error.errors(include_input=False, include_url=False)
    shown = [
        ".".join(short_text(p) if isinstance(p, str) else str(p) for p in item["loc"])
        + f": {item['msg']}"
        for item in found[:_MAX_SHOWN_PROBLEMS]
    ]
    more = len(found) - _MAX_SHOWN_PROBLEMS
    text = "; ".join(shown) + (f"; and {more} more" if more > 0 else "")
    return text if len(text) <= _MAX_PROBLEM_CHARS else text[:_MAX_PROBLEM_CHARS] + "..."


def _read_text(path: Path) -> str | None:
    """The text of the file, or None when there is no file."""
    try:
        raw = read_settings_bytes(path)
    except OSError as exc:
        reason = (
            "it is not a regular file" if isinstance(exc, IsADirectoryError) else type(exc).__name__
        )
        problem = f"the settings file could not be read ({reason})"
        raise SettingsError(message(path, problem, "Check that it is a file you may read")) from exc
    if raw is None:
        return None
    if len(raw) > MAX_SETTINGS_BYTES:
        problem = (
            f"the settings file is too big (over {MAX_SETTINGS_BYTES} bytes), so it was not read"
        )
        raise InvalidSettings(message(path, problem, _FIX))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidSettings(message(path, "the settings file is not valid UTF-8", _FIX)) from exc


def _checked_object(path: Path, text: str) -> None:
    """Raise unless `text` is a JSON object with a version this app reads."""
    try:
        data: Any = json.loads(text)
    except (ValueError, RecursionError) as exc:
        where = (
            f"{exc.msg}, line {exc.lineno}, column {exc.colno}"
            if isinstance(exc, json.JSONDecodeError)
            else type(exc).__name__
        )
        problem = f"the settings file is not valid JSON ({where})"
        raise InvalidSettings(message(path, problem, _FIX)) from exc
    if not isinstance(data, dict):
        problem = f"the settings file must be a JSON object, not {short_text(data)}"
        raise InvalidSettings(message(path, problem, _FIX))
    version = data.get("version")
    if version is None:
        raise InvalidSettings(message(path, "the settings file has no version", _FIX))
    if isinstance(version, int) and not isinstance(version, bool) and version > SETTINGS_VERSION:
        raise UnsupportedSettingsVersion(
            message(
                path,
                f"the settings file has the version {version}, but this app reads up to "
                f"{SETTINGS_VERSION}: it was written by a newer version of Anima Merger Studio",
                "Update the app, or rename the file to start again from the default settings",
            )
        )


def load_settings(path: Path) -> Settings:
    """The settings in `path`, or the defaults when the file does not exist."""
    text = _read_text(path)
    if text is None:
        return Settings()
    # Parsed twice on purpose: once to tell a newer or damaged file apart with a clear message,
    # then by pydantic in JSON mode, where strict types still accept arrays and path strings.
    _checked_object(path, text)
    try:
        return Settings.model_validate_json(text)
    except ValidationError as exc:
        problem = f"the settings file is not valid ({_problems(exc)})"
        raise InvalidSettings(message(path, problem, _FIX)) from exc


def save_settings(path: Path, settings: Settings) -> Path:
    """Write `settings` to `path` (a partial file, then a rename) and return the path.

    A file that is there and cannot be read as settings is never replaced: the error of
    `load_settings` is raised instead.
    """
    load_settings(path)
    try:
        path.parent.mkdir(mode=_CONFIG_FOLDER_MODE, parents=True, exist_ok=True)
    except OSError as exc:
        problem = f"the folder of the settings file could not be created ({type(exc).__name__})"
        raise SettingsError(
            message(path, problem, "Check that the folder above it is writable")
        ) from exc
    text = json.dumps(
        settings.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False
    )
    if path.is_symlink():
        raise SettingsError(
            message(
                path,
                "the settings file is a link, and the app does not write through links",
                "Replace the link with a real file (a copy of the file it points to)",
            )
        )
    return write_text_file(
        text + "\n", path, suffix=SETTINGS_SUFFIX, overwrite=True, mode=_SETTINGS_FILE_MODE
    )
