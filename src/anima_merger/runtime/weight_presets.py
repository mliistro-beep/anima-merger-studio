"""The block weight presets the user saved, by name (no Qt).

They are kept in `weight_presets.json`, beside the settings file and apart from it (decision of
2026-12-13). A preset is the exact text of the weights and the block count they were written for;
unlike the presets of the app it is not a curve, so it is offered only for that block count. A
file that cannot be read is told and never replaced: it holds work of the user.
"""

from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import is_plain
from anima_merger.core.messages import message_t
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_presets import PRESETS
from anima_merger.core.weights_text import MAX_TEXT_CHARS, parse_weights
from anima_merger.i18n import N_, t
from anima_merger.runtime.data_dir import read_limited_bytes
from anima_merger.runtime.private_json import save_private_json
from anima_merger.runtime.settings import validation_problems

PRESETS_FILE_NAME: Final = "weight_presets.json"
PRESETS_VERSION: Final = 1
MAX_SAVED_PRESETS: Final = 100
MAX_NAME_CHARS: Final = 60
_MAX_BYTES: Final = 4_194_304
_FIX = N_(
    "Fix the file by hand, or rename it to start again without presets (the app never overwrites "
    "a file of presets it cannot read)"
)


class WeightPresetError(AnimaMergerError):
    """A saved preset cannot be read, kept or found; the message says what to do."""


def _same_name(one: str, other: str) -> bool:
    return one.casefold() == other.casefold()


def _checked_name(value: str) -> str:
    if not value or value != value.strip():
        raise ValueError(t("the name is empty, or starts or ends with a space"))
    if len(value) > MAX_NAME_CHARS:
        raise ValueError(t("the name is longer than {limit} characters", limit=MAX_NAME_CHARS))
    if not is_plain(value):
        raise ValueError(t("the name has control or invisible characters"))
    return value


class SavedPreset(BaseModel):
    """Weights the user saved: their text, and the block count they were written for."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    name: Annotated[str, AfterValidator(_checked_name)]
    block_count: int
    weights: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)

    @field_validator("block_count")
    @classmethod
    def _known_generation(cls, value: int) -> int:
        if value not in GENERATIONS:
            raise ValueError(t("no model of Anima has {blocks} blocks", blocks=value))
        return value


class SavedPresets(BaseModel):
    """Every saved preset, in the order they were first saved."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    version: Literal[1] = PRESETS_VERSION
    presets: tuple[SavedPreset, ...] = Field(default=(), max_length=MAX_SAVED_PRESETS)

    @field_validator("presets")
    @classmethod
    def _one_per_name(cls, value: tuple[SavedPreset, ...]) -> tuple[SavedPreset, ...]:
        if len({preset.name.casefold() for preset in value}) != len(value):
            raise ValueError(t("a name is given to more than one preset"))
        return value

    def named(self, name: str) -> SavedPreset | None:
        """The preset called `name` (capital letters do not count), or None."""
        return next((preset for preset in self.presets if _same_name(preset.name, name)), None)


def weight_presets_path(settings_path: Path) -> Path:
    """The file of the presets: beside the settings file."""
    return settings_path.with_name(PRESETS_FILE_NAME)


def new_preset(name: str, block_count: int, weights: str) -> SavedPreset:
    """A preset ready to be saved, its name trimmed and its weights read by the parser.

    The names of the presets of the app are refused here only, not when the file is read: a
    later version with a new preset must not make the file of the user invalid."""
    if any(_same_name(name.strip(), app_name) for app_name in PRESETS):
        raise WeightPresetError(
            t(
                "The preset was not saved: {name} is the name of a preset of the app. Give it "
                "another name.",
                name=repr(name.strip()),
            )
        )
    try:
        preset = SavedPreset(name=name.strip(), block_count=block_count, weights=weights)
        parse_weights(build_profile(GENERATIONS[block_count]), weights)
    except ValidationError as exc:
        reasons = (str(item["msg"]) for item in exc.errors(include_url=False))
        raise WeightPresetError(
            t(
                "The preset was not saved: {problems}. Give it another name, with 1 to {limit} "
                "characters.",
                problems="; ".join(text.removeprefix("Value error, ") for text in reasons),
                limit=MAX_NAME_CHARS,
            )
        ) from exc
    except WeightsError as exc:
        raise WeightPresetError(
            t("The preset was not saved: {problems}", problems=str(exc))
        ) from exc
    return preset


def load_presets(path: Path) -> SavedPresets:
    """The presets in `path`, none when there is no file."""
    try:
        raw = read_limited_bytes(path, _MAX_BYTES)
    except OSError as exc:
        problem = N_("the file of your presets could not be read ({reason})")
        raise WeightPresetError(message_t(path, problem, _FIX, reason=type(exc).__name__)) from exc
    if raw is None:
        return SavedPresets()
    if len(raw) > _MAX_BYTES:
        raise WeightPresetError(
            message_t(path, N_("the file of your presets is too big to be read"), _FIX)
        )
    try:
        return SavedPresets.model_validate_json(raw)
    except ValidationError as exc:
        problem = N_("the file of your presets is not valid ({problems})")
        raise WeightPresetError(
            message_t(path, problem, _FIX, problems=validation_problems(exc))
        ) from exc


def save_preset(path: Path, preset: SavedPreset) -> SavedPresets:
    """Add `preset`, or put it in place of the one with its name (the caller asked first)."""
    saved = load_presets(path)
    if saved.named(preset.name) is None:
        if len(saved.presets) >= MAX_SAVED_PRESETS:
            raise WeightPresetError(
                t(
                    "The preset was not saved: you already have {limit}, the most the app keeps. "
                    "Delete one you do not use.",
                    limit=MAX_SAVED_PRESETS,
                )
            )
        presets = (*saved.presets, preset)
    else:
        presets = tuple(preset if _same_name(p.name, preset.name) else p for p in saved.presets)
    changed = SavedPresets(presets=presets)
    save_private_json(path, changed, WeightPresetError)
    return changed


def delete_preset(path: Path, name: str) -> SavedPresets:
    """Take the preset called `name` away; nothing is written when there is none."""
    saved = load_presets(path)
    if saved.named(name) is None:
        return saved
    kept = SavedPresets(presets=tuple(p for p in saved.presets if not _same_name(p.name, name)))
    save_private_json(path, kept, WeightPresetError)
    return kept
