"""The request of one image: what to generate, with which model, LoRAs and values.

Read like every value that comes from outside (the command line, later a form or the metadata
of an image): strict, frozen, with limits. The checkpoint and the LoRAs are full paths of
`.safetensors` files; whether they exist and what they hold is checked by who runs the request.
"""

import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.preview.vram_profile import MIN_BLOCKS, SIDE_STEP
from anima_merger.runtime.settings import MODEL_SUFFIX, AbsolutePath

Sampler = Literal["er_sde", "euler"]
SAMPLERS: Final[tuple[Sampler, ...]] = ("er_sde", "euler")

MAX_LORAS = 16
# A prompt is passed three times on the command line (itself and in the two PNG texts, once
# escaped): this keeps every argument far below the 128 KiB a system allows for one.
MAX_PROMPT_CHARS = 4_000
MIN_SIDE, MAX_SIDE = 256, 4096
MAX_STEPS = 200
MAX_CFG = 30.0
MAX_FLOW_SHIFT = 20.0
MAX_STRENGTH = 10.0
MAX_SEED = 2**32 - 1
MAX_BLOCKS = 256
_MAX_SHOWN_PROBLEMS = 3


RENAME_ADVICE = (
    "it must be a file whose name ends in {suffix}, in lowercase: rename it to end in {suffix}"
)


class GenerationRequestError(AnimaMergerError):
    """The values of the request cannot be used; the message names them."""


def _safetensors(value: Path) -> Path:
    """Exactly `.safetensors`: sd-scripts tells the format with a case-sensitive check and
    loads anything else with torch.load (pickle), so `X.SAFETENSORS` must not get there."""
    if value.suffix != MODEL_SUFFIX:
        raise ValueError(RENAME_ADVICE.format(suffix=MODEL_SUFFIX))
    return value


class LoraUse(BaseModel):
    """A LoRA applied to the image with a strength (negative: it is subtracted)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    path: AbsolutePath
    strength: float = Field(default=1.0, ge=-MAX_STRENGTH, le=MAX_STRENGTH, allow_inf_nan=False)

    _suffix = field_validator("path")(_safetensors)


class GenerationRequest(BaseModel):
    """One image. `blocks` is the block count of the checkpoint, read from its header."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    checkpoint: AbsolutePath
    blocks: int = Field(ge=MIN_BLOCKS, le=MAX_BLOCKS)
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    negative_prompt: str = Field(default="", max_length=MAX_PROMPT_CHARS)
    loras: tuple[LoraUse, ...] = Field(default=(), max_length=MAX_LORAS)
    width: int = Field(default=1024, ge=MIN_SIDE, le=MAX_SIDE)
    height: int = Field(default=1024, ge=MIN_SIDE, le=MAX_SIDE)
    steps: int = Field(default=30, ge=1, le=MAX_STEPS)
    cfg: float = Field(default=6.5, ge=0.0, le=MAX_CFG, allow_inf_nan=False)
    flow_shift: float = Field(default=3.0, gt=0.0, le=MAX_FLOW_SHIFT, allow_inf_nan=False)
    seed: int = Field(default=42, ge=0, le=MAX_SEED)
    sampler: Sampler = "er_sde"

    _suffix = field_validator("checkpoint")(_safetensors)

    @field_validator("prompt", "negative_prompt")
    @classmethod
    def _passable(cls, value: str) -> str:
        if any(char == "\x00" or unicodedata.category(char) == "Cs" for char in value):
            raise ValueError("it has characters that cannot be passed to the generation")
        return value

    @field_validator("width", "height")
    @classmethod
    def _side(cls, value: int) -> int:
        if value % SIDE_STEP:
            raise ValueError(f"it must be a multiple of {SIDE_STEP}")
        return value


def generation_request(values: Mapping[str, object]) -> GenerationRequest:
    """The request made of `values`; GenerationRequestError, naming the first wrong ones."""
    given = dict(values)
    loras = given.get("loras")
    if isinstance(loras, list):  # read back from JSON, where there are no tuples
        given["loras"] = tuple(loras)
    try:
        return GenerationRequest.model_validate(given)
    except ValidationError as exc:
        found = exc.errors(include_input=False, include_url=False)
        shown = [
            ".".join(short_text(p) if isinstance(p, str) else str(p) for p in item["loc"])
            + f": {item['msg']}"
            for item in found[:_MAX_SHOWN_PROBLEMS]
        ]
        more = len(found) - _MAX_SHOWN_PROBLEMS
        text = "; ".join(shown) + (f"; and {more} more" if more > 0 else "")
        raise GenerationRequestError(
            f"The image cannot be generated with these values ({text}). Correct them and try again"
        ) from exc
