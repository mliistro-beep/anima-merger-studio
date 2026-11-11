"""The recipe of a LoRA merge: what a LoRA made from other LoRAs was made from.

Schema version 3 of the recipe key (`core.recipe`; version 1 is the merge of checkpoints, version
2 the bake). Like the others it is canonical JSON, holds no time, no user name and no folder (file
names only, with their SHA-256 or null), and is untrusted input when read back: strict types, no
extra fields, bounded text, typed `RecipeError`s.

It records, for every LoRA in the order given, what the bake recipe records (`BakeLora`: name,
hash, strength that may be negative, block weights, the generation the LoRA was made for and the
one it was mapped to), and for the merge: the generation it ended up in (`target_blocks`), the
`mode` (`concat` or `svd`), the target `rank` (svd only) and the share of the energy of the update
the svd kept (`energy_kept`, 0 to 1, svd only; null if not measured), whether the text encoder part
was included, the metadata option, the format and the precision of the output. This module
imports no torch.
"""

import json
import math
from collections.abc import Sequence
from typing import Annotated, Any, Literal, Self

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
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.recipe import (
    LORA_MERGE_SCHEMA_VERSION,
    MAX_VERSION_CHARS,
    RECIPE_KEY,
    InvalidRecipe,
    Recipe,
    check_generation,
    invalid_recipe,
    plain_text,
)
from anima_merger.core.recipe_bake import BakeLora, BakeRecipe
from anima_merger.core.source_limits import MAX_MERGE_LORAS
from anima_merger.core.weights import BlockWeights

_REDO = (
    "Ignore the recipe: the merged LoRA itself is not affected. To keep a good record, merge "
    "again with this app"
)
_ENERGY_DIGITS = 6


class LoraMergeRecipe(BaseModel):
    """How a merged LoRA was made. Frozen; `to_json` is canonical and deterministic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: StrictInt
    operation: Literal["lora_merge"]
    app_version: Annotated[StrictStr, Field(min_length=1, max_length=MAX_VERSION_CHARS)]
    loras: tuple[BakeLora, ...] = Field(min_length=1, max_length=MAX_MERGE_LORAS)
    target_blocks: StrictInt
    mode: Literal["concat", "svd"]
    rank: StrictInt | None
    energy_kept: StrictInt | StrictFloat | None
    include_text_encoder: StrictBool
    metadata: Literal["merged", "minimal", "first", "all"]
    file_format: Literal["kohya", "peft"]
    precision: Literal["keep", "fp32", "bf16", "fp16"]

    @field_validator("app_version")
    @classmethod
    def _plain_version(cls, value: str) -> str:
        return plain_text(value)

    @field_validator("schema_version")
    @classmethod
    def _known_version(cls, value: int) -> int:
        if value != LORA_MERGE_SCHEMA_VERSION:
            raise ValueError(f"it must be {LORA_MERGE_SCHEMA_VERSION}")
        return value

    @field_validator("target_blocks")
    @classmethod
    def _known_generation(cls, value: int) -> int:
        return check_generation(value)

    @field_validator("energy_kept")
    @classmethod
    def _a_share(cls, value: float | None) -> float | None:
        if value is not None and not (math.isfinite(value) and 0.0 <= value <= 1.0):
            raise ValueError("it must be a number from 0 to 1, or null")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if any(lora.mapped_blocks != self.target_blocks for lora in self.loras):
            raise ValueError("every LoRA must be mapped to the generation the merge ended up in")
        if self.mode == "concat":
            if self.rank is not None or self.energy_kept is not None:
                raise ValueError("the concat mode has no rank and no energy kept: both are null")
        elif self.rank is None or not 1 <= self.rank <= MAX_LORA_RANK:
            raise ValueError(f"the svd mode needs a rank from 1 to {MAX_LORA_RANK}")
        return self

    @property
    def method(self) -> str:
        """The name shown where a merge shows its method."""
        return f"lora merge ({self.mode})"

    def source_labels(self) -> tuple[tuple[str, str], ...]:
        """(label, file name) of each LoRA, in order."""
        return tuple((f"LoRA {n}", lora.file_name) for n, lora in enumerate(self.loras, start=1))

    def _data(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json", exclude={"loras"})
        payload["loras"] = [lora.as_data() for lora in self.loras]
        return payload

    def with_hashes(self, hashes: Sequence[str | None]) -> "LoraMergeRecipe":
        """A copy with the SHA-256 of each LoRA (None: not hashed).

        Raises InvalidRecipe when the number of hashes is not the number of LoRAs or a hash is not
        64 lowercase hexadecimal digits.
        """
        if len(hashes) != len(self.loras):
            raise InvalidRecipe(
                f"{len(hashes)} hashes were given for {len(self.loras)} LoRAs in the recipe. "
                "Give one hash (or none) for each LoRA"
            )
        data = self._data()
        for lora, digest in zip(data["loras"], hashes, strict=True):
            lora["sha256"] = digest
        return self._validated(data)

    def with_energy(self, energy_kept: float | None) -> "LoraMergeRecipe":
        """A copy with the share of energy kept (rounded to 6 digits); InvalidRecipe if it is
        not a number from 0 to 1 or the mode is concat."""
        shown = None if energy_kept is None else round(energy_kept, _ENERGY_DIGITS)
        return self._validated({**self._data(), "energy_kept": shown})

    def _validated(self, data: dict[str, Any]) -> "LoraMergeRecipe":
        try:
            return LoraMergeRecipe.model_validate(data)
        except ValidationError as error:
            raise invalid_recipe(error, _REDO) from error

    def to_json(self) -> str:
        """The canonical text: sorted keys, compact separators, ASCII, no time stamp."""
        return json.dumps(
            self._data(), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )

    def to_metadata(self) -> dict[str, str]:
        """The metadata an output holds for this recipe: one key, `RECIPE_KEY`."""
        return {RECIPE_KEY: self.to_json()}

    def block_weights(self, index: int, profile: ArchProfile) -> BlockWeights:
        """The weights of the LoRA at `index` for `profile`; a WeightsError when they do not fit."""
        return BlockWeights.from_dict(profile, self.loras[index].weights)


def build_lora_merge_recipe(**fields: object) -> LoraMergeRecipe:
    """A validated LoRA merge recipe; InvalidRecipe (never a pydantic error) if it is not."""
    try:
        return LoraMergeRecipe.model_validate(fields)
    except ValidationError as error:
        raise invalid_recipe(error, _REDO) from error


AnyRecipe = Recipe | BakeRecipe | LoraMergeRecipe  # what `read_any_recipe` returns
