"""The settings of an image read back from its PNG, and the checks of each value (no Qt).

Every value comes from a file the user may have downloaded, so each one is checked against the
limits of a generation (`preview.request`): a value that cannot be used is left out (None) and a
note says which one, so the page keeps its own. Texts lose their control characters, NUL
included, and are cut to the length a generation takes. Files are known only by name (never a
folder) and, when the picture says them, by SHA-256 or by the short hash of A1111 (AutoV2: the
first 10 hex digits of the SHA-256).
"""

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Final, Literal

from pydantic import ValidationError

from anima_merger.core.escape import escape_surrogates
from anima_merger.i18n import N_, t
from anima_merger.preview.request import (
    MAX_CFG,
    MAX_FLOW_SHIFT,
    MAX_PROMPT_CHARS,
    MAX_SEED,
    MAX_SIDE,
    MAX_STEPS,
    MAX_STRENGTH,
    MIN_SIDE,
    SAMPLERS,
    BlockScale,
    Sampler,
)
from anima_merger.preview.vram_profile import SIDE_STEP
from anima_merger.runtime.settings import MODEL_SUFFIX

type Maker = Literal["ours", "a1111"]

MAX_NAME_CHARS: Final = 255
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHORT_HASH = re.compile(r"[0-9a-f]{10}")
_KEEP_CONTROLS: Final = ("\n", "\t")

FIELD_NAMES: Final = {
    "steps": N_("steps"),
    "cfg": N_("CFG"),
    "seed": N_("seed"),
    "size": N_("size"),
    "flow_shift": N_("flow shift"),
}


@dataclass(frozen=True)
class NamedFile:
    """A model or a LoRA the picture names: its file name, and its hash when the picture says."""

    name: str
    sha256: str | None = None
    short_hash: str | None = None


@dataclass(frozen=True)
class SettingsLora:
    file: NamedFile
    strength: float
    block_scale: BlockScale | None = None


@dataclass(frozen=True)
class SettingsMerge:
    """A temporary merge the picture was made with: its sources and options, as written."""

    sources: tuple[NamedFile, ...]
    method: str
    weights: str | None = None
    preset: str | None = None
    random_seed: int | None = None
    low: float | None = None
    high: float | None = None
    new_blocks: str = "keep_a"


@dataclass(frozen=True)
class PictureSettings:
    """What a picture says of how it was made; None: not said, or not usable (see `notes`)."""

    maker: Maker
    prompt: str
    negative: str = ""
    checkpoint: NamedFile | None = None
    merge: SettingsMerge | None = None
    loras: tuple[SettingsLora, ...] = ()
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    cfg: float | None = None
    flow_shift: float | None = None
    seed: int | None = None
    sampler: Sampler | None = None
    notes: tuple[str, ...] = ()


def clean_text(value: str, limit: int = MAX_PROMPT_CHARS) -> str:
    """`value` without control characters (line breaks and tabs stay), lone surrogates escaped,
    cut to `limit` characters."""
    kept = "".join(
        char
        for char in escape_surrogates(value)
        if char in _KEEP_CONTROLS or unicodedata.category(char) != "Cc"
    )
    return kept[:limit]


def model_name(value: object) -> str | None:
    """The file name of a model or LoRA named by `value` (the last part of a path written on any
    system, `.safetensors` added when missing), or None when it is no usable name."""
    if not isinstance(value, str):
        return None
    name = clean_text(re.split(r"[\\/]", value)[-1], MAX_NAME_CHARS).strip()
    if not name or name in (".", ".."):
        return None
    return name if name.lower().endswith(MODEL_SUFFIX) else f"{name}{MODEL_SUFFIX}"


def sha256_of(value: object) -> str | None:
    return value if isinstance(value, str) and _SHA256.fullmatch(value) else None


def short_hash_of(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    lowered = value.strip().lower()
    return lowered if _SHORT_HASH.fullmatch(lowered) else None


def number(value: object) -> float | None:
    """A finite number from JSON or from a text, or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def whole(value: object) -> int | None:
    found = number(value)
    return int(found) if found is not None and found.is_integer() else None


def unusable(field: str, value: object) -> str:
    """The note of a value of the picture that is left out."""
    return t(
        "The {field} of the picture ({value}) cannot be used here: the page keeps its own.",
        field=t(FIELD_NAMES[field]),
        value=clean_text(str(value), 40),
    )


class Notes:
    """The values checked one by one, with a note for each one left out. Mutable on purpose:
    it only lives while one picture is read."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, text: str) -> None:
        self.items.append(text)

    def whole_in(self, field: str, value: object, low: int, high: int) -> int | None:
        if value is None:
            return None
        found = whole(value)
        if found is None or not low <= found <= high:
            self.add(unusable(field, value))
            return None
        return found

    def number_in(self, field: str, value: object, low: float, high: float) -> float | None:
        if value is None:
            return None
        found = number(value)
        if found is None or not low <= found <= high:
            self.add(unusable(field, value))
            return None
        return found

    def steps(self, value: object) -> int | None:
        return self.whole_in("steps", value, 1, MAX_STEPS)

    def cfg(self, value: object) -> float | None:
        return self.number_in("cfg", value, 0.0, MAX_CFG)

    def flow_shift(self, value: object) -> float | None:
        found = self.number_in("flow_shift", value, 0.0, MAX_FLOW_SHIFT)
        if found == 0.0:  # the generation needs more than 0
            self.add(unusable("flow_shift", value))
            return None
        return found

    def seed(self, value: object) -> int | None:
        return self.whole_in("seed", value, 0, MAX_SEED)

    def size(self, width: object, height: object) -> tuple[int | None, int | None]:
        if width is None and height is None:
            return None, None
        w, h = whole(width), whole(height)
        if (
            w is None
            or h is None
            or not all(MIN_SIDE <= side <= MAX_SIDE and side % SIDE_STEP == 0 for side in (w, h))
        ):
            self.add(unusable("size", f"{width}x{height}"))
            return None, None
        return w, h

    def sampler(self, value: object) -> Sampler | None:
        if value is None:
            return None
        key = "_".join(str(value).strip().lower().replace("-", " ").split())
        found = next((sampler for sampler in SAMPLERS if sampler == key), None)
        if found is None:
            self.add(
                t(
                    "The sampler of the picture ({name}) is not one of this app: the page keeps "
                    "its own.",
                    name=clean_text(str(value), 40),
                )
            )
        return found

    def strength(self, name: str, value: object) -> float | None:
        found = number(value)
        if found is None or not -MAX_STRENGTH <= found <= MAX_STRENGTH:
            self.add(
                t(
                    "The LoRA {name} of the picture has a strength that cannot be used ({value}) "
                    "and is left out.",
                    name=name,
                    value=clean_text(str(value), 40),
                )
            )
            return None
        return found

    def block_scale(self, name: str, value: object) -> BlockScale | None:
        if value is None:
            return None
        try:
            return BlockScale.model_validate_json(json.dumps(value))
        except (ValidationError, TypeError, ValueError):
            self.add(
                t(
                    "The block scale of the LoRA {name} in the picture cannot be used: the LoRA "
                    "is used on all its blocks.",
                    name=name,
                )
            )
            return None
