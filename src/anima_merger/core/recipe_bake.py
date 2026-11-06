"""The recipe of a bake: what a checkpoint with LoRAs applied into it was made from.

Schema version 2 of the recipe key (`core.recipe`; version 1 is the merge). Like a merge recipe
it is canonical JSON, holds no time, no user name and no folder (file names only, with their
SHA-256 or null), and is untrusted input when read back: strict types, no extra fields, bounded
text, typed `RecipeError`s.

It records the checkpoint (name, hash, block count, prefix) and, for every LoRA in the order they
were applied: name, hash, strength (may be negative), the block weights, the generation the LoRA
was made for (`source_blocks`, with `source_assumed` when that was only a guess) and the block
count it was mapped to (`mapped_blocks`, always the checkpoint's: a smaller LoRA is remapped in
memory). Also the precision of the output and its key prefix. This module imports no torch.
"""

import json
import math
from collections.abc import Sequence
from typing import Annotated, Any, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from anima_merger.core.arch import ArchProfile
from anima_merger.core.recipe import (
    BAKE_SCHEMA_VERSION,
    MAX_SOURCES,
    MAX_VERSION_CHARS,
    RECIPE_KEY,
    FileName,
    InvalidRecipe,
    Precision,
    Prefix,
    Recipe,
    WeightsData,
    check_generation,
    check_sha256,
    invalid_recipe,
    plain_text,
)
from anima_merger.core.weights import BlockWeights

MAX_BAKE_LORAS: Final = MAX_SOURCES - 1  # the checkpoint takes one of the places
_BAKE_REDO = (
    "Ignore the recipe: the model itself is not affected. To keep a good record, bake again "
    "with this app"
)


class BakeCheckpoint(BaseModel):
    """The checkpoint the LoRAs were applied into."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    file_name: FileName
    sha256: StrictStr | None
    block_count: StrictInt
    prefix: Prefix

    @field_validator("sha256")
    @classmethod
    def _hex_digest(cls, value: str | None) -> str | None:
        return check_sha256(value)

    @field_validator("block_count")
    @classmethod
    def _known_generation(cls, value: int) -> int:
        return check_generation(value)


class BakeLora(BaseModel):
    """One LoRA applied: its file, strength, block weights and the generations involved."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    file_name: FileName
    sha256: StrictStr | None
    strength: StrictInt | StrictFloat
    weights: WeightsData
    source_blocks: StrictInt  # the generation the LoRA was made for
    mapped_blocks: StrictInt  # the generation it was read against (the checkpoint's)
    source_assumed: StrictBool  # True: source_blocks is a guess, not stated by the user or file

    @field_validator("sha256")
    @classmethod
    def _hex_digest(cls, value: str | None) -> str | None:
        return check_sha256(value)

    @field_validator("source_blocks", "mapped_blocks")
    @classmethod
    def _known_generation(cls, value: int) -> int:
        return check_generation(value)

    @field_validator("strength")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("it must be a finite number")
        return value

    def as_data(self) -> dict[str, Any]:
        """The fields as plain data (the weights as a dict), for validating a changed copy."""
        return {**self.model_dump(mode="json", exclude={"weights"}), "weights": dict(self.weights)}

    @model_validator(mode="after")
    def _goes_up(self) -> Self:
        if self.source_blocks > self.mapped_blocks:
            raise ValueError("a LoRA is never mapped to a generation with fewer blocks")
        if self.weights.get("block_count") != self.mapped_blocks:
            raise ValueError("the weights must be for the block count the LoRA was mapped to")
        return self


class BakeRecipe(BaseModel):
    """How a baked checkpoint was made. Frozen; `to_json` is canonical and deterministic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: StrictInt
    operation: Literal["bake"]
    app_version: Annotated[StrictStr, Field(min_length=1, max_length=MAX_VERSION_CHARS)]
    checkpoint: BakeCheckpoint
    loras: tuple[BakeLora, ...] = Field(min_length=1, max_length=MAX_BAKE_LORAS)
    precision: Precision
    output_prefix: Prefix

    @field_validator("app_version")
    @classmethod
    def _plain_version(cls, value: str) -> str:
        return plain_text(value)

    @field_validator("schema_version")
    @classmethod
    def _known_version(cls, value: int) -> int:
        if value != BAKE_SCHEMA_VERSION:
            raise ValueError(f"it must be {BAKE_SCHEMA_VERSION}")
        return value

    @model_validator(mode="after")
    def _same_checkpoint(self) -> Self:
        if any(lora.mapped_blocks != self.checkpoint.block_count for lora in self.loras):
            raise ValueError("every LoRA must be mapped to the block count of the checkpoint")
        return self

    @property
    def method(self) -> str:
        """The name shown where a merge shows its method."""
        return "bake"

    def source_labels(self) -> tuple[tuple[str, str], ...]:
        """(label, file name) of the checkpoint and of each LoRA, in order."""
        return (
            ("checkpoint", self.checkpoint.file_name),
            *((f"LoRA {n}", lora.file_name) for n, lora in enumerate(self.loras, start=1)),
        )

    def with_hashes(self, hashes: Sequence[str | None]) -> "BakeRecipe":
        """A copy with the SHA-256 of the checkpoint and then of each LoRA (None: not hashed).

        Raises InvalidRecipe when the number of hashes is not 1 plus the number of LoRAs or a
        hash is not 64 lowercase hexadecimal digits.
        """
        if len(hashes) != 1 + len(self.loras):
            raise InvalidRecipe(
                f"{len(hashes)} hashes were given for 1 checkpoint and {len(self.loras)} LoRAs "
                "in the recipe. Give one hash (or none) for each file"
            )
        try:
            checkpoint = BakeCheckpoint.model_validate(
                {**self.checkpoint.model_dump(), "sha256": hashes[0]}
            )
            loras = tuple(
                BakeLora.model_validate({**lora.as_data(), "sha256": digest})
                for lora, digest in zip(self.loras, hashes[1:], strict=True)
            )
        except ValidationError as error:
            raise invalid_recipe(error, _BAKE_REDO) from error
        return self.model_copy(update={"checkpoint": checkpoint, "loras": loras})

    def to_json(self) -> str:
        """The canonical text: sorted keys, compact separators, ASCII, no time stamp."""
        payload = self.model_dump(mode="json", exclude={"loras"})
        payload["loras"] = [lora.as_data() for lora in self.loras]
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )

    def to_metadata(self) -> dict[str, str]:
        """The metadata an output holds for this recipe: one key, `RECIPE_KEY`."""
        return {RECIPE_KEY: self.to_json()}

    def block_weights(self, index: int, profile: ArchProfile) -> BlockWeights:
        """The weights of the LoRA at `index` for `profile`; a WeightsError when they do not fit."""
        return BlockWeights.from_dict(profile, self.loras[index].weights)


def build_bake_recipe(**fields: object) -> BakeRecipe:
    """A validated bake recipe from its fields; InvalidRecipe (never a pydantic error) if not."""
    try:
        return BakeRecipe.model_validate(fields)
    except ValidationError as error:
        raise invalid_recipe(error, _BAKE_REDO) from error


AnyRecipe = Recipe | BakeRecipe  # what `read_any_recipe` returns
