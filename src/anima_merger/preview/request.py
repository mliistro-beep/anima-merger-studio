"""The request of one image: what to generate, with which model, LoRAs and values.

Read like every value that comes from outside (the command line, later a form or the metadata
of an image): strict, frozen, with limits. The checkpoint and the LoRAs are full paths of
`.safetensors` files; whether they exist and what they hold is checked by who runs the request.
"""

import re
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.core.methods_registry import METHODS
from anima_merger.core.source_limits import MAX_RANDOM_SEED, MAX_SOURCES
from anima_merger.core.weights_names import MAX_WEIGHT
from anima_merger.core.weights_presets import PRESETS
from anima_merger.core.weights_text import MAX_TEXT_CHARS
from anima_merger.preview.vram_profile import MIN_BLOCKS, SIDE_STEP
from anima_merger.runtime.settings import MODEL_SUFFIX, AbsolutePath

Sampler = Literal["er_sde", "euler"]
SAMPLERS: Final[tuple[Sampler, ...]] = ("er_sde", "euler")

MAX_LORAS = 16
# A prompt is passed three times on the command line (itself and in the two PNG texts, once
# escaped): this keeps every argument far below the 128 KiB a system allows for one.
MAX_PROMPT_CHARS = 4_000
# The text encoder reads at most this many tokens of a prompt; the rest is cut (generate.py).
MAX_TEXT_TOKENS = 512
MIN_SIDE, MAX_SIDE = 256, 4096
MAX_STEPS = 200
MAX_CFG = 30.0
MAX_FLOW_SHIFT = 20.0
MAX_STRENGTH = 10.0
MAX_SEED = 2**32 - 1
MAX_BLOCKS = 256
MAX_MERGE_SEED = MAX_RANDOM_SEED
_MAX_SHOWN_PROBLEMS = 3


# The file names that sd-scripts takes for one part of a split model and expands into the other
# parts: `get_split_weight_filenames` in sd-scripts' library/safetensors_utils.py, which applies
# this expression to the base name (the generation script switches the expansion off for the
# merge, but a plain --model would be expanded).
SPLIT_NAME = re.compile(r"^(.*?)(\d+)-of-(\d+)\.safetensors$")
SPLIT_ADVICE = (
    "the file name looks like one part of a split model (...-NNNNN-of-NNNNN.safetensors), which "
    "the generation script would expand into other files: rename the file, for example without "
    "the '-of-' part"
)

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


class BlockScale(BaseModel):
    """The blocks of a LoRA that are scaled by `value` (0 removes them, 0.5 halves them, a
    negative value subtracts them): their `lora_up` weights are multiplied by it while the model
    loads, which is the same as a strength of its own for those blocks. The blocks are those of
    the main blocks of the transformer, counted from 0, in order and without repeats."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    blocks: tuple[int, ...] = Field(min_length=1, max_length=MAX_BLOCKS)
    value: float = Field(ge=-MAX_STRENGTH, le=MAX_STRENGTH, allow_inf_nan=False)

    @field_validator("blocks")
    @classmethod
    def _ordered(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if value[0] < 0 or any(b >= a for a, b in zip(value[1:], value, strict=False)):
            raise ValueError(
                "the blocks must be 0 or more, in increasing order and without repeats"
            )
        return value


class LoraUse(BaseModel):
    """A LoRA applied to the image with a strength (negative: it is subtracted), and optionally
    a scale for some of its blocks (`BlockScale`)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    path: AbsolutePath
    strength: float = Field(default=1.0, ge=-MAX_STRENGTH, le=MAX_STRENGTH, allow_inf_nan=False)
    block_scale: BlockScale | None = None

    _suffix = field_validator("path")(_safetensors)


class MergeUse(BaseModel):
    """A temporary merge of checkpoints, made while the model loads (`generate --merge`): the
    sources in the order of their roles and the options of `merge` (see
    `core.weights_options`; the weights are given in exactly one of three ways, or none)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    sources: tuple[AbsolutePath, ...] = Field(min_length=2, max_length=MAX_SOURCES)
    method: str
    weights: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    preset: str | None = None
    random_seed: int | None = Field(default=None, ge=0, le=MAX_MERGE_SEED)
    low: float | None = Field(default=None, ge=-MAX_WEIGHT, le=MAX_WEIGHT, allow_inf_nan=False)
    high: float | None = Field(default=None, ge=-MAX_WEIGHT, le=MAX_WEIGHT, allow_inf_nan=False)
    new_blocks: Literal["keep_a", "from_source"] = "keep_a"

    @field_validator("sources")
    @classmethod
    def _suffixes(cls, value: tuple[Path, ...]) -> tuple[Path, ...]:
        return tuple(_safetensors(path) for path in value)

    @field_validator("method")
    @classmethod
    def _known_method(cls, value: str) -> str:
        if value not in METHODS:
            raise ValueError(f"it must be one of {', '.join(METHODS)}")
        return value

    @field_validator("preset")
    @classmethod
    def _known_preset(cls, value: str | None) -> str | None:
        if value is not None and value not in PRESETS:
            raise ValueError(f"it must be one of {', '.join(PRESETS)}")
        return value

    @model_validator(mode="after")
    def _one_way_of_giving_weights(self) -> Self:
        given = [v for v in (self.weights, self.preset, self.random_seed) if v is not None]
        if len(given) > 1:
            raise ValueError("give the weights as a text, a preset or a random seed, not several")
        return self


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
    merge: MergeUse | None = None  # the model is made by merging, and `checkpoint` is model A

    _suffix = field_validator("checkpoint")(_safetensors)

    @field_validator("checkpoint")
    @classmethod
    def _not_split(cls, value: Path) -> Path:
        if SPLIT_NAME.match(value.name):
            raise ValueError(SPLIT_ADVICE)
        return value

    @property
    def model_files(self) -> tuple[Path, ...]:
        """The files the model is made of: the checkpoint, or the sources of the merge."""
        return (self.checkpoint,) if self.merge is None else self.merge.sources

    @field_validator("prompt", "negative_prompt")
    @classmethod
    def _passable(cls, value: str) -> str:
        if any(char == "\x00" or unicodedata.category(char) == "Cs" for char in value):
            raise ValueError("it has characters that cannot be passed to the generation")
        return value

    @model_validator(mode="after")
    def _block_scales_fit(self) -> Self:
        scaled = [(lora, lora.block_scale) for lora in self.loras if lora.block_scale is not None]
        for lora, scale in scaled:
            if scale.blocks[-1] >= self.blocks:
                raise ValueError(
                    f"the scaled block {scale.blocks[-1]} of {lora.path.name} does not exist: "
                    f"the checkpoint has {self.blocks} blocks (0 to {self.blocks - 1})"
                )
        files = [lora.path.resolve() for lora in self.loras]  # a link is the same file
        for lora, _ in scaled:
            if files.count(lora.path.resolve()) > 1:
                raise ValueError(
                    f"{lora.path.name} has a block scale and is listed more than once, and the "
                    "scale would reach only one of the copies. List the file once (add the "
                    "strengths into one)"
                )
        return self

    @field_validator("width", "height")
    @classmethod
    def _side(cls, value: int) -> int:
        if value % SIDE_STEP:
            raise ValueError(f"it must be a multiple of {SIDE_STEP}")
        return value


def _request_error(exc: ValidationError, subject: str) -> GenerationRequestError:
    """The error that names the first wrong values; `subject` says what cannot be done."""
    found = exc.errors(include_input=False, include_url=False)
    shown = [
        ".".join(short_text(p) if isinstance(p, str) else str(p) for p in item["loc"])
        + f": {item['msg']}"
        for item in found[:_MAX_SHOWN_PROBLEMS]
    ]
    more = len(found) - _MAX_SHOWN_PROBLEMS
    text = "; ".join(shown) + (f"; and {more} more" if more > 0 else "")
    return GenerationRequestError(
        f"{subject} with these values ({text}). Correct them and try again"
    )


def merge_use(values: Mapping[str, object]) -> MergeUse:
    """The merge made of `values`; GenerationRequestError, naming the first wrong ones."""
    try:
        return MergeUse.model_validate(dict(values))
    except ValidationError as exc:
        raise _request_error(exc, "The merge cannot be made") from exc


def generation_request(values: Mapping[str, object]) -> GenerationRequest:
    """The request made of `values`; GenerationRequestError, naming the first wrong ones."""
    given = dict(values)
    loras = given.get("loras")
    if isinstance(loras, list):  # read back from JSON, where there are no tuples
        given["loras"] = tuple(loras)
    try:
        return GenerationRequest.model_validate(given)
    except ValidationError as exc:
        raise _request_error(exc, "The image cannot be generated") from exc
