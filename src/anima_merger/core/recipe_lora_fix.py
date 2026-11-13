"""The recipe of a conflict fix: which two LoRAs a LoRA was made from, and how.

Schema version 5 of the recipe key (`core.recipe`; 1 is the merge of checkpoints, 2 the bake, 3
the LoRA merge, 4 the extraction). Like the others it is canonical JSON, holds no time, no user
name and no folder (file names only, with their SHA-256 or null), and is untrusted input when
read back: strict types, no extra fields, bounded text, finite numbers, typed `RecipeError`s. It
imports no torch.

It records the REFERENCE (kept as it is) and the LoRA that was FIXED, each as the other LoRA
recipes record a LoRA (`BakeLora`: name, hash, strength 1, neutral block weights, the generation
it was made for and the one it was mapped to, which are the same here because the fix does not
remap), the generation (`target_blocks`), the `method` (`projection`), the `amount` (0 to 1), the
`directions` (`all` or how many of the strongest directions of the reference were removed in each
module, up to `MAX_FIX_RANK`), the `side` (`output` or `input`: which matrices of the LoRA were
changed), the `blocks` that were corrected (null: all of them), the metadata option and the
precision of the output (`keep`: the type of the LoRA that was fixed).

The recipe is as strict as the fix is: both LoRAs at strength 1 with neutral block weights, none
of them remapped (made for, and read against, the generation of the fix), and the two hashes, when
they are given, different (the same content twice is not a pair).

It is read with `parse_lora_fix_recipe` and `read_lora_fix_recipe`, and by the readers of any
recipe (`core.recipe.parse_any_recipe`).
"""

import json
from collections.abc import Sequence
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.compat_fix_thresholds import (
    FULL_AMOUNT,
    MAX_FIX_RANK,
    NO_AMOUNT,
    PAIR_STRENGTH,
)
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_rank_rules import is_finite_number
from anima_merger.core.recipe import (
    LORA_FIX_SCHEMA_VERSION,
    MAX_VERSION_CHARS,
    RECIPE_KEY,
    InvalidRecipe,
    check_generation,
    invalid_recipe,
    loaded_recipe_object,
    plain_text,
)
from anima_merger.core.recipe_bake import BakeLora
from anima_merger.core.weights import BlockWeights

__all__ = [
    "LORA_FIX_SCHEMA_VERSION",
    "LoraFixRecipe",
    "build_lora_fix_recipe",
    "parse_lora_fix_recipe",
    "read_lora_fix_recipe",
]
_REDO = (
    "Ignore the recipe: the LoRA itself is not affected. To keep a good record, fix the LoRA "
    "again with this app"
)
_VERSION_FIELD = "schema_version"


class LoraFixRecipe(BaseModel):
    """How a LoRA was fixed against another. Frozen; `to_json` is canonical and deterministic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: StrictInt
    operation: Literal["lora_fix"]
    app_version: Annotated[StrictStr, Field(min_length=1, max_length=MAX_VERSION_CHARS)]
    reference: BakeLora
    fix: BakeLora
    target_blocks: StrictInt
    method: Literal["projection"]
    amount: StrictInt | StrictFloat
    directions: Annotated[StrictInt, Field(ge=1, le=MAX_FIX_RANK)] | Literal["all"]
    side: Literal["output", "input"]
    blocks: tuple[Annotated[StrictInt, Field(ge=0)], ...] | None = Field(min_length=1)
    metadata: Literal["merged", "minimal", "first", "all"]
    precision: Literal["keep", "fp32", "bf16", "fp16"]

    @field_validator("app_version")
    @classmethod
    def _plain_version(cls, value: str) -> str:
        return plain_text(value)

    @field_validator("schema_version")
    @classmethod
    def _known_version(cls, value: int) -> int:
        if value != LORA_FIX_SCHEMA_VERSION:
            raise ValueError(f"it must be {LORA_FIX_SCHEMA_VERSION}")
        return value

    @field_validator("target_blocks")
    @classmethod
    def _known_generation(cls, value: int) -> int:
        return check_generation(value)

    @field_validator("amount")
    @classmethod
    def _a_share(cls, value: float) -> float:
        if not (is_finite_number(value) and NO_AMOUNT <= value <= FULL_AMOUNT):
            raise ValueError("it must be a number from 0 to 1")
        return value

    @field_validator("blocks")
    @classmethod
    def _in_order(cls, value: tuple[int, ...] | None) -> tuple[int, ...] | None:
        return None if value is None else tuple(sorted(value))

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        neutral = BlockWeights(build_profile(GENERATIONS[self.target_blocks])).to_dict()
        for lora in (self.reference, self.fix):
            if lora.mapped_blocks != self.target_blocks or lora.source_blocks != lora.mapped_blocks:
                raise ValueError(
                    "both LoRAs must be made for the generation of the fix: the fix does not remap"
                )
            if lora.strength != PAIR_STRENGTH:
                raise ValueError(f"the strength of both LoRAs must be {PAIR_STRENGTH:g}")
            if dict(lora.weights) != neutral:
                raise ValueError("the block weights of both LoRAs must be neutral")
        if None not in (self.reference.sha256, self.fix.sha256) and (
            self.reference.sha256 == self.fix.sha256
        ):
            raise ValueError("the two LoRAs have the same content: they are not a pair")
        if self.blocks is not None:
            if len(set(self.blocks)) != len(self.blocks):
                raise ValueError("a block is listed twice in blocks")
            if max(self.blocks) >= self.target_blocks:
                raise ValueError(f"blocks must be below the {self.target_blocks} blocks")
        return self

    @property
    def method_name(self) -> str:
        """The name shown where a merge shows its method."""
        return f"lora fix ({self.method})"

    def source_labels(self) -> tuple[tuple[str, str], ...]:
        """(label, file name) of the reference and of the LoRA that was fixed."""
        return (("reference", self.reference.file_name), ("fixed", self.fix.file_name))

    def _data(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json", exclude={"reference", "fix"})
        payload["reference"] = self.reference.as_data()
        payload["fix"] = self.fix.as_data()
        return payload

    def with_hashes(self, hashes: Sequence[str | None]) -> "LoraFixRecipe":
        """A copy with the SHA-256 of the reference and then of the fixed LoRA (None: not
        hashed). Raises InvalidRecipe when there are not two hashes or one is not 64 lowercase
        hexadecimal digits."""
        if len(hashes) != 2:
            raise InvalidRecipe(
                f"{len(hashes)} hashes were given for 2 LoRAs in the recipe. Give one hash (or "
                "none) for the reference and one for the LoRA to fix"
            )
        data = self._data()
        data["reference"] = {**data["reference"], "sha256": hashes[0]}
        data["fix"] = {**data["fix"], "sha256": hashes[1]}
        try:
            return LoraFixRecipe.model_validate(data)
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


def build_lora_fix_recipe(**fields: object) -> LoraFixRecipe:
    """A validated conflict fix recipe; InvalidRecipe (never a pydantic error) if it is not."""
    try:
        return LoraFixRecipe.model_validate(fields)
    except ValidationError as error:
        raise invalid_recipe(error, _REDO) from error


def parse_lora_fix_recipe(text: str) -> LoraFixRecipe:
    """The conflict fix recipe in `text`, or an InvalidRecipe that says why."""
    data = loaded_recipe_object(text)
    version = data.get(_VERSION_FIELD)
    if version != LORA_FIX_SCHEMA_VERSION or isinstance(version, bool):
        raise InvalidRecipe(
            f"this is not the recipe of a conflict fix: its {_VERSION_FIELD} is "
            f"{version!r} and a conflict fix has {LORA_FIX_SCHEMA_VERSION}. Read it with the "
            "function for any recipe, or show it with 'anima-merger recipe'"
        )
    try:
        return LoraFixRecipe.model_validate(data)
    except ValidationError as error:
        raise invalid_recipe(error, _REDO) from error


def read_lora_fix_recipe(header: SafetensorsHeader) -> LoraFixRecipe | None:
    """The conflict fix recipe in the metadata of a file, or None when it has none; a damaged one,
    or the recipe of another operation, raises InvalidRecipe."""
    text = header.metadata.get(RECIPE_KEY)
    return None if text is None else parse_lora_fix_recipe(text)
