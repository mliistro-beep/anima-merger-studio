"""The recipe of a merge: what an output was made from, stored in its safetensors metadata.

One metadata key, `anima_merger.recipe`, holds one JSON text that is canonical (sorted keys,
compact separators, ASCII only), so the same merge always gives the same text. It holds no time,
no user name and no folder: sources are named by file name only (never a path) with their SHA-256
(or null when the user skipped the hashes). A recipe is what the app needs to show how a model
was made and to load the settings back into a page.

A recipe read from a file is untrusted input. `parse_recipe` caps the size, parses the JSON,
refuses a schema version it does not know (a newer one with its own message) and validates every
field with pydantic (strict types, no extra fields, bounded text). Every failure is a typed
`RecipeError` that says what to do. The block weights are stored as `BlockWeights.to_dict()`
data and checked again, for a given profile, when they are turned back into `BlockWeights`.

A bake (LoRAs applied into a checkpoint) has its own recipe, schema version 2
(`core.recipe_bake.BakeRecipe`; an app that knows only version 1 reports it as made with a newer
version). A merge of LoRAs into one LoRA has schema version 3 (`core.recipe_lora_merge`), the
extraction of a LoRA from two checkpoints version 4 (`core.recipe_lora_extract`), a conflict fix
of a LoRA against another version 5 (`core.recipe_lora_fix`).
`parse_any_recipe` and `read_any_recipe` return a `Recipe` (merge), a `BakeRecipe`, a
`LoraMergeRecipe`, a `LoraExtractRecipe` or a `LoraFixRecipe` according to the version: the code
that shows or scans any recipe uses them, relying on what all have (`method`, `source_labels()`,
`to_metadata()`, `to_json()`).
`parse_recipe` and `read_recipe` are for code that needs a merge recipe: they refuse the others
with a clear message.

This module imports no torch: a Turbo check or a library listing can read a recipe cheaply.
"""

import json
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from anima_merger.core.arch import GENERATIONS, PREFIXES, ArchProfile
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.methods_registry import METHODS, method_info
from anima_merger.core.source_limits import MAX_SOURCES
from anima_merger.core.weights import BlockWeights

RECIPE_KEY: Final = "anima_merger.recipe"
SCHEMA_VERSION: Final = 1  # the version of a merge recipe
BAKE_SCHEMA_VERSION: Final = 2  # the version of a bake recipe (core.recipe_bake)
LORA_MERGE_SCHEMA_VERSION: Final = 3  # the version of a LoRA merge recipe (core.recipe_lora_merge)
LORA_EXTRACT_SCHEMA_VERSION: Final = 4  # a LoRA extraction recipe (core.recipe_lora_extract)
LORA_FIX_SCHEMA_VERSION: Final = 5  # a conflict fix recipe (core.recipe_lora_fix)
MAX_KNOWN_VERSION: Final = LORA_FIX_SCHEMA_VERSION
# A real recipe is about 2 KB (weights of 52 blocks included); 256 KiB is far above any use.
MAX_RECIPE_CHARS: Final = 262_144
MAX_FILE_NAME_CHARS: Final = 255
MAX_WEIGHTS_DEPTH: Final = 6  # the real weights are 3 levels deep
MAX_WEIGHTS_NODES: Final = 20_000
MAX_PROBLEM_CHARS: Final = 600
MAX_VERSION_CHARS: Final = 64
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MAX_SHOWN_PROBLEMS = 3
_REDO = (
    "Open the model in a tool that can show it, or ignore the recipe: the model itself is not "
    "affected. To keep a good record, merge again with this app"
)
_VERSION_FIELD = "schema_version"

if TYPE_CHECKING:
    from anima_merger.core.recipe_bake import BakeRecipe
    from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
    from anima_merger.core.recipe_lora_fix import LoraFixRecipe
    from anima_merger.core.recipe_lora_merge import LoraMergeRecipe

Precision = Literal["keep", "fp32", "bf16", "fp16", "fp8"]
NewBlocks = Literal["keep_a", "from_source"]


class RecipeError(AnimaMergerError):
    """Base of the errors raised when a recipe cannot be read."""


class InvalidRecipe(RecipeError):
    """The recipe text is damaged, edited by hand, or does not follow the schema."""


class UnsupportedRecipeVersion(RecipeError):
    """The recipe was written by a newer version of the app."""


def plain_text(value: str) -> str:
    if any(unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in value):
        raise ValueError("it has control or invisible characters")
    return value


def _file_name(value: str) -> str:
    plain_text(value)
    if not 1 <= len(value) <= MAX_FILE_NAME_CHARS:
        raise ValueError(f"it must have 1 to {MAX_FILE_NAME_CHARS} characters")
    if "/" in value or "\\" in value or value in (".", ".."):
        raise ValueError("it must be a file name only, never a path")
    return value


FileName = Annotated[StrictStr, AfterValidator(_file_name)]
Prefix = Annotated[StrictStr, AfterValidator(lambda v: _one_of(v, PREFIXES))]


def _one_of(value: str, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise ValueError(f"it must be one of {', '.join(allowed)}")
    return value


def check_sha256(value: str | None) -> str | None:
    """The digest if it is 64 lowercase hexadecimal digits or None; ValueError otherwise."""
    if value is not None and _SHA256.fullmatch(value) is None:
        raise ValueError("it must be 64 lowercase hexadecimal digits, or null")
    return value


def check_generation(value: int) -> int:
    """The block count if it is a known generation; ValueError otherwise."""
    if value not in GENERATIONS:
        raise ValueError(f"it must be one of {', '.join(str(n) for n in GENERATIONS)}")
    return value


class RecipeSource(BaseModel):
    """One input of the merge: its role, file name, hash (or None) and what the app read."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: StrictStr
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


def _check_weights(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """Plain JSON data only: finite numbers, text keys, bounded depth and size (no recursion)."""
    pending: list[tuple[Any, int]] = [(value, 1)]
    seen = 0
    while pending:
        item, depth = pending.pop()
        seen += 1
        if seen > MAX_WEIGHTS_NODES:
            raise ValueError(f"it has more than {MAX_WEIGHTS_NODES} entries")
        if depth > MAX_WEIGHTS_DEPTH:
            raise ValueError(f"it is nested deeper than {MAX_WEIGHTS_DEPTH} levels")
        if isinstance(item, Mapping):
            if not all(isinstance(key, str) for key in item):
                raise ValueError("its names must be text")
            pending.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list | tuple):
            pending.extend((child, depth + 1) for child in item)
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("it holds a number that is not finite (NaN or infinity)")
        elif not (item is None or isinstance(item, str | int)):
            raise ValueError(f"it holds a value of type {type(item).__name__}, not plain data")
    return value


def _freeze(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(value))


WeightsData = Annotated[Mapping[str, Any], AfterValidator(_check_weights), AfterValidator(_freeze)]


class Recipe(BaseModel):
    """How an output was made. Frozen; `to_json` is canonical and deterministic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: StrictInt
    app_version: Annotated[StrictStr, Field(min_length=1, max_length=MAX_VERSION_CHARS)]
    method: StrictStr
    sources: tuple[RecipeSource, ...] = Field(min_length=2, max_length=MAX_SOURCES)
    weights: WeightsData
    precision: Precision
    output_prefix: Prefix
    new_blocks: NewBlocks
    seed: Annotated[StrictInt, Field(ge=-(2**63), lt=2**63)] | None

    @field_validator("app_version")
    @classmethod
    def _plain_version(cls, value: str) -> str:
        return plain_text(value)

    @field_validator("schema_version")
    @classmethod
    def _known_version(cls, value: int) -> int:
        if value != SCHEMA_VERSION:
            raise ValueError(f"it must be {SCHEMA_VERSION}")
        return value

    @field_validator("method")
    @classmethod
    def _known_method(cls, value: str) -> str:
        return _one_of(value, tuple(METHODS))

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        roles = [source.role for source in self.sources]
        if roles != [chr(ord("A") + index) for index in range(len(roles))]:
            raise ValueError("the roles of the sources must be A, B, C... in order")
        info = method_info(self.method)
        count = len(self.sources)
        if count < info.min_inputs or (not info.variable_count and count != info.min_inputs):
            wanted = f"at least {info.min_inputs}" if info.variable_count else str(info.min_inputs)
            raise ValueError(f"the method {self.method} takes {wanted} sources, not {count}")
        if self.weights.get("block_count") != self.sources[0].block_count:
            raise ValueError(
                "the weights must be for the block count of model A (the first source)"
            )
        return self

    def source_labels(self) -> tuple[tuple[str, str], ...]:
        """(role, file name) of each source, in order."""
        return tuple((source.role, source.file_name) for source in self.sources)

    def with_hashes(self, hashes: Sequence[str | None]) -> "Recipe":
        """A copy with the SHA-256 of each source (None for a source not hashed), checked.

        Raises InvalidRecipe when the number of hashes is not the number of sources or a hash is
        not 64 lowercase hexadecimal digits.
        """
        if len(hashes) != len(self.sources):
            raise InvalidRecipe(
                f"{len(hashes)} hashes were given for {len(self.sources)} sources in the "
                "recipe. Give one hash (or none) for each source"
            )
        try:
            sources = tuple(
                RecipeSource.model_validate({**source.model_dump(), "sha256": digest})
                for source, digest in zip(self.sources, hashes, strict=True)
            )
        except ValidationError as error:
            raise InvalidRecipe(f"the recipe is not valid ({_problems(error)}). {_REDO}") from error
        return self.model_copy(update={"sources": sources})

    def to_json(self) -> str:
        """The canonical text: sorted keys, compact separators, ASCII, no time stamp."""
        payload = {
            **self.model_dump(mode="json", exclude={"weights"}),
            "weights": dict(self.weights),
        }
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )

    def to_metadata(self) -> dict[str, str]:
        """The metadata an output holds for this recipe: one key, `RECIPE_KEY`."""
        return {RECIPE_KEY: self.to_json()}

    def block_weights(self, profile: ArchProfile) -> BlockWeights:
        """The weights for `profile`; a WeightsError (BlockCountMismatch for another generation)
        when they do not fit."""
        return BlockWeights.from_dict(profile, self.weights)


def _location(parts: tuple[Any, ...]) -> str:
    shown = ".".join(short_text(p) if isinstance(p, str) else str(p) for p in parts)
    return shown or "the recipe"


def _problems(error: ValidationError) -> str:
    """The first problems, each with its place (a field name from the file is shortened and
    escaped by `short_text`), and the count of the others; at most `MAX_PROBLEM_CHARS`."""
    found = error.errors(include_input=False, include_url=False)
    shown = [f"{_location(item['loc'])}: {item['msg']}" for item in found[:_MAX_SHOWN_PROBLEMS]]
    text = "; ".join(shown) + (
        f"; and {len(found) - _MAX_SHOWN_PROBLEMS} more" if len(found) > _MAX_SHOWN_PROBLEMS else ""
    )
    return text if len(text) <= MAX_PROBLEM_CHARS else text[:MAX_PROBLEM_CHARS] + "..."


def loaded_recipe_object(text: str) -> dict[str, Any]:
    if len(text) > MAX_RECIPE_CHARS:
        raise InvalidRecipe(
            f"the recipe is too big ({len(text)} characters, the limit is {MAX_RECIPE_CHARS}), "
            f"so it was not read. {_REDO}"
        )
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise InvalidRecipe(
            f"the recipe is not valid JSON ({type(error).__name__}). {_REDO}"
        ) from error
    if not isinstance(data, dict):
        raise InvalidRecipe(f"the recipe must be a JSON object, not {short_text(data)}. {_REDO}")
    return data


def parse_any_recipe(
    text: str,
) -> "Recipe | BakeRecipe | LoraMergeRecipe | LoraExtractRecipe | LoraFixRecipe":
    """The recipe in `text` (a merge, a bake, a LoRA merge, a LoRA extraction or a conflict fix),
    or an InvalidRecipe / UnsupportedRecipeVersion that says why."""
    data = loaded_recipe_object(text)
    version = data.get(_VERSION_FIELD)
    if isinstance(version, int) and not isinstance(version, bool) and version > MAX_KNOWN_VERSION:
        raise UnsupportedRecipeVersion(
            f"the recipe has the schema version {version}, but this app reads up to "
            f"{MAX_KNOWN_VERSION}: the model was made with a newer version of Anima Merger "
            "Studio. Update the app to read it; the model itself is not affected"
        )
    try:
        if version == BAKE_SCHEMA_VERSION:
            from anima_merger.core.recipe_bake import BakeRecipe  # noqa: PLC0415 - cycle

            return BakeRecipe.model_validate(data)
        if version == LORA_MERGE_SCHEMA_VERSION:
            from anima_merger.core.recipe_lora_merge import LoraMergeRecipe  # noqa: PLC0415 - cycle

            return LoraMergeRecipe.model_validate(data)
        if version == LORA_EXTRACT_SCHEMA_VERSION:
            from anima_merger.core.recipe_lora_extract import (  # noqa: PLC0415 - cycle
                LoraExtractRecipe,
            )

            return LoraExtractRecipe.model_validate(data)
        if version == LORA_FIX_SCHEMA_VERSION:
            from anima_merger.core.recipe_lora_fix import LoraFixRecipe  # noqa: PLC0415 - cycle

            return LoraFixRecipe.model_validate(data)
        return Recipe.model_validate(data)
    except ValidationError as error:
        raise InvalidRecipe(f"the recipe is not valid ({_problems(error)}). {_REDO}") from error


def parse_recipe(text: str) -> Recipe:
    """The merge recipe in `text`; InvalidRecipe for a bake recipe (see `parse_any_recipe`)."""
    recipe = parse_any_recipe(text)
    if not isinstance(recipe, Recipe) and recipe.schema_version == LORA_EXTRACT_SCHEMA_VERSION:
        raise InvalidRecipe(
            "this is the recipe of a LoRA extraction (a LoRA made from the difference of two "
            "checkpoints), not of a merge of checkpoints. Read it with the function for any "
            "recipe, or show it with 'anima-merger recipe'"
        )
    if not isinstance(recipe, Recipe) and recipe.schema_version == LORA_FIX_SCHEMA_VERSION:
        raise InvalidRecipe(
            "this is the recipe of a conflict fix (a LoRA corrected against another LoRA), not of "
            "a merge of checkpoints. Read it with the function for any recipe, or show it with "
            "'anima-merger recipe'"
        )
    if not isinstance(recipe, Recipe) and recipe.schema_version == LORA_MERGE_SCHEMA_VERSION:
        raise InvalidRecipe(
            "this is the recipe of a LoRA merge (LoRAs merged into one LoRA), not of a merge of "
            "checkpoints. Read it with the function for any recipe, or show it with "
            "'anima-merger recipe'"
        )
    if not isinstance(recipe, Recipe):
        raise InvalidRecipe(
            "this is the recipe of a bake (LoRAs applied into a checkpoint), not of a merge. "
            "Read it with the function for any recipe, or show it with 'anima-merger recipe'"
        )
    return recipe


def read_any_recipe(
    header: SafetensorsHeader,
) -> "Recipe | BakeRecipe | LoraMergeRecipe | LoraExtractRecipe | LoraFixRecipe | None":
    """The recipe (merge, bake, LoRA merge, LoRA extraction or conflict fix) in the metadata of a
    file, or None when it has none; damaged ones raise."""
    text = header.metadata.get(RECIPE_KEY)
    return None if text is None else parse_any_recipe(text)


def read_recipe(header: SafetensorsHeader) -> Recipe | None:
    """The merge recipe in the metadata of a file, or None when it has none; damaged ones raise,
    and so does the recipe of a bake (see `read_any_recipe`)."""
    text = header.metadata.get(RECIPE_KEY)
    return None if text is None else parse_recipe(text)


def invalid_recipe(error: ValidationError, redo: str = _REDO) -> InvalidRecipe:
    """The InvalidRecipe for a pydantic error: the first problems, with their place, then `redo`."""
    return InvalidRecipe(f"the recipe is not valid ({_problems(error)}). {redo}")


def build_recipe(**fields: Any) -> Recipe:
    """A validated recipe from its fields; InvalidRecipe (never a pydantic error) when not valid."""
    try:
        return Recipe.model_validate(fields)
    except ValidationError as error:
        raise InvalidRecipe(f"the recipe is not valid ({_problems(error)}). {_REDO}") from error
