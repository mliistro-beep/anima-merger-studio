"""What a checkpoint merge is asked to do, and what it returns.

A `MergeRequest` is immutable and checked when it is made: the method must exist and fit the
number of models, the output prefix must be one of the two the app writes (or None to keep the
one of model A), `new_blocks` must be a known mode and the seed an integer (it is only recorded
in the recipe: no method here is random). The weights must be built for the profile of model A
(`BlockWeights` of `detect_anima(header_a).profile`); that, and everything that needs the files,
is checked by `check_merge`.

`inputs` are the headers in the order of the roles of the method: A, B (weighted_sum, slerp,
cosine_a, cosine_b), A, B, C (add_difference), or the anchor A and two or more others
(model_stock). `precision` None keeps the stored type of each tensor of A. `hash_sources`
computes the SHA-256 of every source for the recipe (it reads each file once: turn it off to save
the time, the recipe then stores null).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import get_args

from anima_merger.core.arch import PREFIXES
from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.merge_errors import InvalidMergeRequest
from anima_merger.core.methods_registry import method_info
from anima_merger.core.precision import Precision
from anima_merger.core.recipe import Recipe
from anima_merger.core.remap_errors import UnknownNewBlocksMode, UnknownPrefix
from anima_merger.core.remap_merge_map import NewBlocks
from anima_merger.core.safety_types import Finding, messages
from anima_merger.core.source_limits import MAX_SOURCES
from anima_merger.core.weights import BlockWeights

DEFAULT_OUTPUT_PREFIX = "net."


@dataclass(frozen=True)
class MergeRequest:
    """The inputs and options of one checkpoint merge; see the module text."""

    method: str
    inputs: tuple[SafetensorsHeader, ...]
    weights: BlockWeights
    precision: Precision | None = None
    output_prefix: str | None = DEFAULT_OUTPUT_PREFIX  # None: keep the prefix of model A
    new_blocks: NewBlocks = "keep_a"
    seed: int | None = None
    hash_sources: bool = True

    def __post_init__(self) -> None:
        info = method_info(self.method)  # UnknownMethod
        _check_count(
            self.method, len(self.inputs), info.roles, info.min_inputs, info.variable_count
        )
        if len(self.inputs) > MAX_SOURCES:
            raise InvalidMergeRequest(
                f"{len(self.inputs)} models were given, but a merge records at most "
                f"{MAX_SOURCES} (one letter each, A to Z). Remove some models"
            )
        if self.output_prefix is not None and self.output_prefix not in PREFIXES:
            raise UnknownPrefix(
                f"{short_text(self.output_prefix)} is not a prefix this app writes "
                f"({' or '.join(repr(p) for p in PREFIXES)}). Choose one of those two, or keep "
                "the prefix of model A"
            )
        if self.new_blocks not in get_args(NewBlocks):
            raise UnknownNewBlocksMode(
                f"{short_text(self.new_blocks)} is not a way of filling the new blocks. Choose "
                "'keep_a' (the values of model A) or 'from_source' (the block they were copied "
                "from, unverified on Anima)"
            )
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise InvalidMergeRequest(
                f"the seed must be a whole number or none, not {short_text(self.seed)}. "
                "Type a whole number such as 42, or leave it empty"
            )


def _check_count(
    method: str, count: int, roles: tuple[str, ...], least: int, variable: bool
) -> None:
    if count >= least and (variable or count == least):
        return
    if variable:
        wanted = f"at least {least} models (the anchor A and two or more others)"
    else:
        wanted = f"exactly {least} models ({', '.join(roles)})"
    advice = "Add the missing models" if count < least else "Remove the extra models"
    raise InvalidMergeRequest(
        f"the method {method} takes {wanted}, and {count} were given. {advice}, or choose "
        "another method"
    )


@dataclass(frozen=True)
class MergeStats:
    """What happened to the tensors of A: counts of tensors, not of values.

    `blended` went through the method; `copied` are tensors the merge never blends (buffers such
    as pos_embedder, opaque groups such as the Semantic Connector, integers); `kept_weight_zero`
    had an effective weight of 0; `kept_unmatched` had no tensor in at least one other model (a
    block inserted in A with `keep_a`) so A's values stay. `reencoded` is how many tensors were
    written in another type than the stored one (they overlap with the other counts).
    """

    blended: int
    copied: int
    kept_weight_zero: int
    kept_unmatched: int
    reencoded: int


@dataclass(frozen=True)
class MergeResult:
    """The file written, what the user has to be told, the recipe stored in it, and the counts."""

    path: Path
    findings: tuple[Finding, ...]
    recipe: Recipe
    stats: MergeStats

    @property
    def warnings(self) -> tuple[str, ...]:
        """The messages of the findings, as the CLI prints them."""
        return messages(self.findings)
