"""The recipe of a LoRA extraction: which two checkpoints a LoRA is the difference of.

Schema version 4 of the recipe key (`core.recipe`; 1 is the merge of checkpoints, 2 the bake, 3
the LoRA merge). Like the others it is canonical JSON, holds no time, no user name and no folder
(file names only, with their SHA-256 or null), and is untrusted input when read back: strict
types, no extra fields, bounded text, finite numbers, typed `RecipeError`s. It imports no torch.

It records the base checkpoint A and the tuned checkpoint B (name, hash, block count, file
prefix: the two must be of the same generation), the `groups` of modules the LoRA covers
(`attn_mlp`, `adaln`, `llm_adapter`), the rank rule (`rank` is the rank of a fixed rule or the
most a dynamic one may give per module; `rank_method` and `rank_param` are written only for a
dynamic rule, `sv_ratio` or `sv_fro`, as in the recipe of a LoRA merge), the share of the energy
of the difference the LoRA kept (`energy_kept`, 0 to 1; null for a fixed rank, whose header is
written before the energy is known: the extraction reports it when it ran), the settings of the
SVD (`svd`: method, oversample, power iterations, seed), the format and the precision.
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

from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.lora_merge_errors import InvalidLoraMergeRequest
from anima_merger.core.lora_rank_rules import RankMethod, RankRule, is_finite_number
from anima_merger.core.recipe import (
    LORA_EXTRACT_SCHEMA_VERSION,
    MAX_VERSION_CHARS,
    RECIPE_KEY,
    InvalidRecipe,
    invalid_recipe,
    plain_text,
)
from anima_merger.core.recipe_bake import BakeCheckpoint

_REDO = (
    "Ignore the recipe: the LoRA itself is not affected. To keep a good record, extract again "
    "with this app"
)
_ENERGY_DIGITS = 6
GroupName = Literal["attn_mlp", "adaln", "llm_adapter"]


class SvdSettings(BaseModel):
    """The settings of the SVD that found the factors: `method` is `exact` when every module was
    solved exactly, `randomized` when none was, `mixed` otherwise."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: Literal["exact", "randomized", "mixed"]
    oversample: Annotated[StrictInt, Field(ge=0, le=MAX_LORA_RANK)]
    power_iterations: Annotated[StrictInt, Field(ge=0, le=100)]
    seed: Annotated[StrictInt, Field(ge=0, lt=2**63)]


class LoraExtractRecipe(BaseModel):
    """How an extracted LoRA was made. Frozen; `to_json` is canonical and deterministic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: StrictInt
    operation: Literal["lora_extract"]
    app_version: Annotated[StrictStr, Field(min_length=1, max_length=MAX_VERSION_CHARS)]
    base: BakeCheckpoint
    tuned: BakeCheckpoint
    groups: tuple[GroupName, ...] = Field(min_length=1, max_length=3)
    rank: StrictInt
    rank_method: Literal["sv_ratio", "sv_fro"] | None = None
    rank_param: StrictInt | StrictFloat | None = None
    energy_kept: StrictInt | StrictFloat | None
    svd: SvdSettings
    file_format: Literal["kohya", "peft"]
    precision: Literal["keep", "fp32", "bf16", "fp16"]

    @field_validator("app_version")
    @classmethod
    def _plain_version(cls, value: str) -> str:
        return plain_text(value)

    @field_validator("schema_version")
    @classmethod
    def _known_version(cls, value: int) -> int:
        if value != LORA_EXTRACT_SCHEMA_VERSION:
            raise ValueError(f"it must be {LORA_EXTRACT_SCHEMA_VERSION}")
        return value

    @field_validator("groups")
    @classmethod
    def _no_repeats(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("a group of modules is listed twice")
        return value

    @field_validator("rank")
    @classmethod
    def _a_rank(cls, value: int) -> int:
        if not 1 <= value <= MAX_LORA_RANK:
            raise ValueError(f"it must be a rank from 1 to {MAX_LORA_RANK}")
        return value

    @field_validator("energy_kept")
    @classmethod
    def _a_share(cls, value: float | None) -> float | None:
        if value is not None and not (is_finite_number(value) and 0.0 <= value <= 1.0):
            raise ValueError("it must be a number from 0 to 1, or null")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.base.block_count != self.tuned.block_count:
            raise ValueError("the two checkpoints must be of the same generation")
        if self.rank_method is None:
            if self.rank_param is not None:
                raise ValueError("a rank parameter needs a rank method: rank_method is null")
            return self
        try:
            RankRule(RankMethod(self.rank_method), self.rank_param, self.rank)
        except InvalidLoraMergeRequest as error:
            raise ValueError(f"the rank rule is not valid: {error}") from error
        return self

    @property
    def method(self) -> str:
        """The name shown where a merge shows its method."""
        return "lora extract"

    @property
    def rank_rule(self) -> RankRule:
        """The rank rule the recipe records (a fixed rank when it has no method)."""
        method = RankMethod.FIXED if self.rank_method is None else RankMethod(self.rank_method)
        return RankRule(method, None if self.rank_method is None else self.rank_param, self.rank)

    def source_labels(self) -> tuple[tuple[str, str], ...]:
        """(label, file name) of the base and the tuned checkpoint."""
        return (("base", self.base.file_name), ("tuned", self.tuned.file_name))

    def _data(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        for key in ("rank_method", "rank_param"):  # absent means a fixed rank
            if payload[key] is None:
                del payload[key]
        return payload

    def with_hashes(self, hashes: Sequence[str | None]) -> "LoraExtractRecipe":
        """A copy with the SHA-256 of the base and then of the tuned checkpoint (None: not
        hashed). Raises InvalidRecipe when there are not two hashes or one is not 64 lowercase
        hexadecimal digits."""
        if len(hashes) != 2:
            raise InvalidRecipe(
                f"{len(hashes)} hashes were given for 2 checkpoints in the recipe. Give one hash "
                "(or none) for the base and one for the tuned checkpoint"
            )
        data = self._data()
        data["base"] = {**data["base"], "sha256": hashes[0]}
        data["tuned"] = {**data["tuned"], "sha256": hashes[1]}
        return self._validated(data)

    def with_energy(self, energy_kept: float | None) -> "LoraExtractRecipe":
        """A copy with the share of energy kept (rounded to 6 digits); InvalidRecipe if it is
        not a number from 0 to 1."""
        shown = None if energy_kept is None else round(energy_kept, _ENERGY_DIGITS)
        return self._validated({**self._data(), "energy_kept": shown})

    def _validated(self, data: dict[str, Any]) -> "LoraExtractRecipe":
        try:
            return LoraExtractRecipe.model_validate(data)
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


def build_lora_extract_recipe(**fields: object) -> LoraExtractRecipe:
    """A validated LoRA extraction recipe; InvalidRecipe (never a pydantic error) if it is not."""
    try:
        return LoraExtractRecipe.model_validate(fields)
    except ValidationError as error:
        raise invalid_recipe(error, _REDO) from error
