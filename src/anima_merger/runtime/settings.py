"""The settings file: what the user chose, read back as untrusted input.

`settings.json` (in the config folder, see runtime/data_dir.py) holds the data folder, the model
files the user linked instead of downloading them, the GPU, the folder of the images, the
language of the explanations, the folders of the LoRA Library and those of the new models. It is
plain indented JSON, so it can be read and fixed by hand.

A file that cannot be read or is not valid is an error that says what is wrong: the app never
replaces it with the defaults, and `save_settings` refuses to write over it.
"""

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Self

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
from anima_merger.core.messages import message_t
from anima_merger.core.safe_write import write_text_file
from anima_merger.i18n import N_, t
from anima_merger.runtime.data_dir import MAX_PATH_CHARS, MAX_SETTINGS_BYTES, read_settings_bytes
from anima_merger.runtime.language import Language

SETTINGS_VERSION: Final = 1
SETTINGS_SUFFIX: Final = ".json"
MAX_LINKED_MODELS: Final = 64
MAX_GPU_INDEX: Final = 63
MAX_LIBRARY_DIRS: Final = 32
MAX_NOTICE_VERSION: Final = 1000
MODEL_SUFFIX: Final = ".safetensors"
# Where the Library asks Civitai about a file (M4.8d): nowhere until the user chooses; "both"
# asks civitai.com, then civitai.red when .com does not have it.
CivitaiChoice = Literal["off", "com", "red", "both"]
CIVITAI_CHOICES: Final[tuple[CivitaiChoice, ...]] = ("off", "com", "red", "both")
# The highest level of the Civitai images the Library downloads (M5r6), with the level number
# Civitai gives them; R, X and XXX only once the user unlocked the adult levels.
ImageLimit = Literal["PG", "PG-13", "R", "X", "XXX"]
IMAGE_LIMITS: Final[tuple[ImageLimit, ...]] = ("PG", "PG-13", "R", "X", "XXX")
IMAGE_LEVELS: Final[dict[ImageLimit, int]] = {"PG": 1, "PG-13": 2, "R": 4, "X": 8, "XXX": 16}
ADULT_LIMITS: Final[frozenset[ImageLimit]] = frozenset({"R", "X", "XXX"})
SAFE_LIMIT: Final[ImageLimit] = "PG-13"

_CONFIG_FOLDER_MODE = 0o700  # the XDG specification asks for it
_SETTINGS_FILE_MODE = 0o600  # the file names folders and files of the user: private
_MAX_SHOWN_PROBLEMS = 3
_MAX_PROBLEM_CHARS = 600
_MODEL_KEY = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FIX = N_(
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
        raise ValueError(t("it must be text, the full path of a folder or file"))
    if not 1 <= len(value) <= MAX_PATH_CHARS:
        raise ValueError(t("it must have 1 to {limit} characters", limit=MAX_PATH_CHARS))
    if any(unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in value):
        raise ValueError(t("it has control or invisible characters"))
    if not Path(value).is_absolute():
        raise ValueError(t("it must be a full path, not a relative one"))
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
            raise ValueError(t("it must be 1 to 64 lowercase letters, digits, '_', '.' or '-'"))
        return value

    @field_validator("path")
    @classmethod
    def _safetensors_only(cls, value: Path) -> Path:
        if value.suffix.lower() != MODEL_SUFFIX:
            raise ValueError(t("it must be a {suffix} file", suffix=MODEL_SUFFIX))
        return value

    @field_validator("sha256")
    @classmethod
    def _hex_digest(cls, value: str) -> str:
        if _SHA256.fullmatch(value) is None:
            raise ValueError(t("it must be 64 lowercase hexadecimal digits"))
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
    # The folders the LoRA Library looks through (M4.8), in the order the user added them.
    library_dirs: tuple[AbsolutePath, ...] = Field(default=(), max_length=MAX_LIBRARY_DIRS)
    civitai_sites: CivitaiChoice = "off"
    # The images of Civitai (M5r6): downloaded during a search, up to the limit
    civitai_images: bool = True
    civitai_image_limit: ImageLimit = SAFE_LIMIT
    civitai_adult: bool = False  # the user unlocked R, X and XXX after a warning
    # Where Browse of an Output file opens, by kind of file (None: beside the input).
    checkpoint_output_dir: AbsolutePath | None = None
    lora_output_dir: AbsolutePath | None = None
    # The version of the notice "Before you start" the user accepted (M5r8; None: not yet)
    accepted_notice: int | None = Field(default=None, ge=1, le=MAX_NOTICE_VERSION)

    @field_validator("version")
    @classmethod
    def _known_version(cls, value: int) -> int:
        if value != SETTINGS_VERSION:
            raise ValueError(t("it must be {version}", version=SETTINGS_VERSION))
        return value

    @model_validator(mode="after")
    def _one_link_per_model(self) -> Self:
        seen: set[str] = set()
        for model in self.linked_models:
            if model.key in seen:
                raise ValueError(t("the model {key} is linked more than once", key=repr(model.key)))
            seen.add(model.key)
        return self

    @model_validator(mode="after")
    def _adult_limit_unlocked(self) -> Self:
        if self.civitai_image_limit in ADULT_LIMITS and not self.civitai_adult:
            raise ValueError(
                t(
                    "the image limit {limit} needs the adult levels unlocked",
                    limit=self.civitai_image_limit,
                )
            )
        return self

    @field_validator("library_dirs")
    @classmethod
    def _one_entry_per_folder(cls, value: tuple[Path, ...]) -> tuple[Path, ...]:
        if len(set(value)) != len(value):
            raise ValueError(t("a folder is listed more than once"))
        return value

    def linked_model(self, key: str) -> LinkedModel | None:
        """The link the user saved for the model `key`, or None."""
        return next((model for model in self.linked_models if model.key == key), None)


def with_data_dir(settings: Settings, data_dir: Path) -> Settings:
    """`settings` with another data folder, validated like one read from the file."""
    try:
        return Settings.model_validate({**settings.model_dump(), "data_dir": data_dir})
    except ValidationError as exc:
        raise SettingsError(
            t(
                "{path}: this cannot be the data folder ({problems}). Give the path of a folder",
                path=repr(str(data_dir)),
                problems=validation_problems(exc),
            )
        ) from exc


def with_civitai_sites(settings: Settings, choice: CivitaiChoice) -> Settings:
    """`settings` with the Civitai sites the Library may ask (`off`: none)."""
    return Settings.model_validate({**dict(settings), "civitai_sites": choice})


def with_civitai_images(
    settings: Settings,
    *,
    on: bool | None = None,
    limit: ImageLimit | None = None,
    adult: bool | None = None,
) -> Settings:
    """`settings` with the choices about Civitai images that are given. Locking the adult levels
    brings a limit above PG-13 back to PG-13; an adult limit needs them unlocked."""
    unlocked = settings.civitai_adult if adult is None else adult
    chosen = settings.civitai_image_limit if limit is None else limit
    if limit is None and not unlocked and chosen in ADULT_LIMITS:
        chosen = SAFE_LIMIT
    if chosen in ADULT_LIMITS and not unlocked:
        raise InvalidSettings(
            t(
                "the image limit {limit} shows adult content: unlock the adult levels first "
                "(--adult in the terminal, or the box in Settings), only if you are an adult",
                limit=chosen,
            )
        )
    return Settings.model_validate(
        {
            **dict(settings),
            "civitai_images": settings.civitai_images if on is None else on,
            "civitai_image_limit": chosen,
            "civitai_adult": unlocked,
        }
    )


def with_output_dir(settings: Settings, field: str, folder: str | None) -> Settings:
    """`settings` with `folder` as the output folder `field` (None: none)."""
    try:
        return Settings.model_validate({**dict(settings), field: folder})
    except ValidationError as exc:
        raise SettingsError(
            t(
                "{path}: this cannot be an output folder ({problems}). Give the full path of a "
                "folder",
                path=repr(folder),
                problems=validation_problems(exc),
            )
        ) from exc


def with_linked_model(settings: Settings, link: LinkedModel) -> Settings:
    """`settings` with `link` in place of the link of the same model, or added after the others."""
    if settings.linked_model(link.key) is not None:
        links = tuple(link if old.key == link.key else old for old in settings.linked_models)
    else:
        links = (*settings.linked_models, link)
    if len(links) > MAX_LINKED_MODELS:
        raise SettingsError(
            t(
                "the settings already have {limit} linked models, the most the app "
                "keeps. Remove one you do not use (anima-merger models unlink NAME)",
                limit=MAX_LINKED_MODELS,
            )
        )
    return Settings.model_validate({**dict(settings), "linked_models": links})


def without_linked_model(settings: Settings, key: str) -> Settings:
    """`settings` without the link of the model `key` (unchanged when there is none)."""
    links = tuple(model for model in settings.linked_models if model.key != key)
    return Settings.model_validate({**dict(settings), "linked_models": links})


def with_library_dir(settings: Settings, folder: Path) -> Settings:
    """`settings` with `folder` added after the other Library folders (unchanged when listed)."""
    try:
        normal = _absolute_path(folder)
    except ValueError as exc:
        raise SettingsError(
            t(
                "{path}: this cannot be a folder of the Library ({problem}). Give the full path "
                "of a folder, for example /home/me/LoRA",
                path=repr(str(folder)),
                problem=str(exc),
            )
        ) from exc
    if normal in settings.library_dirs:
        return settings
    if len(settings.library_dirs) >= MAX_LIBRARY_DIRS:
        raise SettingsError(
            t(
                "the Library already has {limit} folders, the most the app keeps. Remove one "
                "you do not use, or choose a folder above several of them",
                limit=MAX_LIBRARY_DIRS,
            )
        )
    return Settings.model_validate(
        {**dict(settings), "library_dirs": (*settings.library_dirs, normal)}
    )


def without_library_dir(settings: Settings, folder: Path) -> Settings:
    """`settings` without the Library folder `folder` (unchanged when it is not listed)."""
    normal = Path(os.path.normpath(folder))
    kept = tuple(item for item in settings.library_dirs if item != normal)
    if kept == settings.library_dirs:
        return settings
    return Settings.model_validate({**dict(settings), "library_dirs": kept})


def validation_problems(error: ValidationError) -> str:
    """The first problems with their place, and the count of the others; bounded in size."""
    found = error.errors(include_input=False, include_url=False)
    shown = [
        ".".join(short_text(p) if isinstance(p, str) else str(p) for p in item["loc"])
        + f": {str(item['msg']).removeprefix('Value error, ')}"
        for item in found[:_MAX_SHOWN_PROBLEMS]
    ]
    more = len(found) - _MAX_SHOWN_PROBLEMS
    text = "; ".join(shown)
    if more > 0:
        text = t("{problems}; and {more} more", problems=text, more=more)
    return text if len(text) <= _MAX_PROBLEM_CHARS else text[:_MAX_PROBLEM_CHARS] + "..."


def _read_text(path: Path) -> str | None:
    """The text of the file, or None when there is no file."""
    try:
        raw = read_settings_bytes(path)
    except OSError as exc:
        advice = N_("Check that it is a file you may read")
        if isinstance(exc, IsADirectoryError):
            problem = N_("the settings file could not be read (it is not a regular file)")
            raise SettingsError(message_t(path, problem, advice)) from exc
        problem = N_("the settings file could not be read ({reason})")
        raise SettingsError(message_t(path, problem, advice, reason=type(exc).__name__)) from exc
    if raw is None:
        return None
    if len(raw) > MAX_SETTINGS_BYTES:
        problem = N_("the settings file is too big (over {limit} bytes), so it was not read")
        raise InvalidSettings(message_t(path, problem, _FIX, limit=MAX_SETTINGS_BYTES))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidSettings(
            message_t(path, N_("the settings file is not valid UTF-8"), _FIX)
        ) from exc


def _checked_object(path: Path, text: str) -> None:
    """Raise unless `text` is a JSON object with a version this app reads."""
    try:
        data: Any = json.loads(text)
    except (ValueError, RecursionError) as exc:
        if isinstance(exc, json.JSONDecodeError):
            problem = N_(
                "the settings file is not valid JSON ({reason}, line {line}, column {column})"
            )
            raise InvalidSettings(
                message_t(path, problem, _FIX, reason=exc.msg, line=exc.lineno, column=exc.colno)
            ) from exc
        problem = N_("the settings file is not valid JSON ({reason})")
        raise InvalidSettings(message_t(path, problem, _FIX, reason=type(exc).__name__)) from exc
    if not isinstance(data, dict):
        problem = N_("the settings file must be a JSON object, not {found}")
        raise InvalidSettings(message_t(path, problem, _FIX, found=short_text(data)))
    version = data.get("version")
    if version is None:
        raise InvalidSettings(message_t(path, N_("the settings file has no version"), _FIX))
    if isinstance(version, int) and not isinstance(version, bool) and version > SETTINGS_VERSION:
        raise UnsupportedSettingsVersion(
            message_t(
                path,
                N_(
                    "the settings file has the version {version}, but this app reads up to "
                    "{supported}: it was written by a newer version of Anima Merger Studio"
                ),
                N_("Update the app, or rename the file to start again from the default settings"),
                version=version,
                supported=SETTINGS_VERSION,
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
        problem = N_("the settings file is not valid ({problems})")
        raise InvalidSettings(
            message_t(path, problem, _FIX, problems=validation_problems(exc))
        ) from exc


def save_settings(path: Path, settings: Settings) -> Path:
    """Write `settings` to `path` (a partial file, then a rename) and return the path.

    A file that is there and cannot be read as settings is never replaced: the error of
    `load_settings` is raised instead.
    """
    load_settings(path)
    try:
        path.parent.mkdir(mode=_CONFIG_FOLDER_MODE, parents=True, exist_ok=True)
    except OSError as exc:
        problem = N_("the folder of the settings file could not be created ({reason})")
        advice = N_("Check that the folder above it is writable")
        raise SettingsError(message_t(path, problem, advice, reason=type(exc).__name__)) from exc
    text = json.dumps(
        settings.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False
    )
    if path.is_symlink():
        raise SettingsError(
            message_t(
                path,
                N_("the settings file is a link, and the app does not write through links"),
                N_("Replace the link with a real file (a copy of the file it points to)"),
            )
        )
    return write_text_file(
        text + "\n", path, suffix=SETTINGS_SUFFIX, overwrite=True, mode=_SETTINGS_FILE_MODE
    )
