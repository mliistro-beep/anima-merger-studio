"""What a LoRA merge is asked to do: N LoRAs into one new LoRA, and the options of the output.

A `LoraMergeRequest` is immutable and checked when it is made. Each `MergeEntry` has the LoRA
header, its strength (any finite number, negative subtracts the LoRA), its block weights (None:
neutral; given, they must be built for the generation the merge ends up in, which is the
largest one among the LoRAs: `check_lora_merge` verifies that) and, optionally, the generation
the LoRA was made for (else the stamp of the file, else a guess from its blocks).

`mode` is `concat` (the default: the ranks are put side by side, nothing is lost, the rank of a
module is the sum of the ranks) or `svd` (the sum of the updates is reduced, losing what the
smaller singular values hold). The `svd` mode needs either a `rank` (the same for every module)
or a `rank_rule` (`core.lora_rank_rules`: the rank of each module follows its singular values),
not both; a fixed rule is turned into the rank. `rule` is the rule the svd mode works with. Both
mean nothing for `concat`. `include_text_encoder` False leaves the `lora_te_*` modules out.
`metadata` says what goes into the metadata of the output (see `core.lora_merge_metadata`).
`file_format` is the format of the output; `precision` None keeps the type the factors of
the first LoRA are stored in (fp8 is not allowed: its values are too small for a LoRA).
`hash_sources` computes the SHA-256 of every file for the recipe.
"""

import math
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import get_args

from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.lora_format.model import LoraFileFormat
from anima_merger.core.lora_merge_errors import InvalidLoraMergeRequest
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.precision import Precision
from anima_merger.core.source_limits import MAX_MERGE_LORAS
from anima_merger.core.weights import BlockWeights


class MergeMode(StrEnum):
    """How the LoRAs are combined."""

    CONCAT = "concat"
    SVD = "svd"


class MetadataMode(StrEnum):
    """What the metadata of the merged LoRA holds besides the recipe."""

    MERGED = "merged"
    MINIMAL = "minimal"
    FIRST = "first"
    ALL = "all"


_FORMATS: tuple[str, ...] = get_args(LoraFileFormat)


@dataclass(frozen=True)
class MergeEntry:
    """One LoRA of a merge; see the module text."""

    header: SafetensorsHeader
    strength: float = 1.0
    weights: BlockWeights | None = None
    source_blocks: int | None = None

    def __post_init__(self) -> None:
        name = short_text(self.header.path.name)
        strength = self.strength
        if (
            isinstance(strength, bool)
            or not isinstance(strength, int | float)
            or not math.isfinite(strength)
        ):
            raise InvalidLoraMergeRequest(
                f"the strength of the LoRA {name} must be a finite number, not "
                f"{short_text(strength)}. Use a number such as 1.0, or a negative one to "
                "subtract the LoRA"
            )
        blocks = self.source_blocks
        if blocks is not None and (isinstance(blocks, bool) or not isinstance(blocks, int)):
            raise InvalidLoraMergeRequest(
                f"the generation the LoRA {name} was made for must be a whole number of blocks "
                f"or none, not {short_text(blocks)}. Type a block count such as 28, or leave "
                "it empty"
            )


@dataclass(frozen=True)
class LoraMergeRequest:
    """The inputs and options of one LoRA merge; see the module text."""

    loras: tuple[MergeEntry, ...]
    mode: MergeMode = MergeMode.CONCAT
    rank: int | None = None
    include_text_encoder: bool = True
    metadata: MetadataMode = MetadataMode.MERGED
    file_format: LoraFileFormat = "kohya"
    precision: Precision | None = None
    hash_sources: bool = True
    rank_rule: RankRule | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "loras", tuple(self.loras))
        object.__setattr__(self, "mode", _enum(MergeMode, self.mode, "mode"))
        object.__setattr__(self, "metadata", _enum(MetadataMode, self.metadata, "metadata option"))
        if not self.loras:
            raise InvalidLoraMergeRequest(
                "a LoRA merge needs at least one LoRA and none was given. Add the LoRA to merge"
            )
        if len(self.loras) > MAX_MERGE_LORAS:
            raise InvalidLoraMergeRequest(
                f"{len(self.loras)} LoRAs were given, but a merge records at most "
                f"{MAX_MERGE_LORAS}. Merge the LoRAs in two steps, or remove some"
            )
        self._check_rank()
        self._normalize_fixed_rule()
        if self.file_format not in _FORMATS:
            raise InvalidLoraMergeRequest(
                f"the output format {short_text(self.file_format)} is not known. Choose "
                f"{' or '.join(_FORMATS)}"
            )
        if self.precision is Precision.FP8 or (
            self.precision is not None and not isinstance(self.precision, Precision)
        ):
            raise InvalidLoraMergeRequest(
                "the output precision of a LoRA must be fp32, bf16 or fp16, or none to keep the "
                "type of the first LoRA: the values of a LoRA are too small for fp8"
            )

    def _check_rank(self) -> None:
        rank, rule = self.rank, self.rank_rule
        if rule is not None and not isinstance(rule, RankRule):
            raise InvalidLoraMergeRequest(
                f"the rank rule must be a RankRule, not {short_text(rule)}. Build it with "
                "RankRule(method, param, max_rank)"
            )
        if self.mode is MergeMode.CONCAT:
            if rank is not None or rule is not None:
                given = short_text(rank) if rank is not None else "a rank rule"
                raise InvalidLoraMergeRequest(
                    f"a rank ({given}) only applies to the svd mode; the concat mode "
                    "keeps all the ranks side by side. Remove the rank, or choose the svd mode"
                )
            return
        if rank is not None and rule is not None:
            raise InvalidLoraMergeRequest(
                "give a rank or a rank rule, not both: the rank is the same for every module "
                "and a rule sets it from the singular values. Remove one of them"
            )
        if rank is None and rule is None:
            raise InvalidLoraMergeRequest(
                "the svd mode needs a rank or a rank rule and none was given. Give the rank "
                f"of the merged LoRA, from 1 to {MAX_LORA_RANK}, or a rank rule"
            )
        if rule is None:
            self._check_whole_rank(rank)

    @staticmethod
    def _check_whole_rank(rank: object) -> None:
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise InvalidLoraMergeRequest(
                f"the svd mode needs a rank that is a whole number, not {short_text(rank)}. "
                f"Give the rank of the merged LoRA, from 1 to {MAX_LORA_RANK}"
            )
        if not 1 <= rank <= MAX_LORA_RANK:
            raise InvalidLoraMergeRequest(
                f"the rank {rank} is outside what a LoRA can hold (1 to {MAX_LORA_RANK}). "
                "Choose a rank in that range"
            )

    def _normalize_fixed_rule(self) -> None:
        """A fixed rule is the same thing as a rank: keep only the rank."""
        rule = self.rank_rule
        if rule is not None and rule.method is RankMethod.FIXED:
            object.__setattr__(self, "rank", rule.max_rank)
            object.__setattr__(self, "rank_rule", None)

    @property
    def rule(self) -> RankRule | None:
        """The rule of the svd mode (a fixed one for a rank); None for concat."""
        if self.mode is MergeMode.CONCAT:
            return None
        return self.rank_rule or RankRule(RankMethod.FIXED, None, self.rank or 1)

    def with_entries(self, loras: tuple[MergeEntry, ...]) -> "LoraMergeRequest":
        """A copy of the request with other LoRAs."""
        return replace(self, loras=loras)


def _enum[E: StrEnum](kind: type[E], value: object, what: str) -> E:
    """`value` (a member or its text) as a member of `kind`, else InvalidLoraMergeRequest."""
    if isinstance(value, str):
        for item in kind:
            if item.value == value:
                return item
    choices = ", ".join(item.value for item in kind)
    raise InvalidLoraMergeRequest(
        f"the {what} {short_text(value)} is not known. Choose one of: {choices}"
    )
