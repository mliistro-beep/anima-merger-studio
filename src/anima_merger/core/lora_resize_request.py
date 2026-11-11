"""What a LoRA resize is asked to do: one LoRA reduced to a lower rank, by SVD.

A `LoraResizeRequest` is immutable and checked when it is made. It holds the header of the LoRA,
the `RankRule` that sets the rank of each module (`core.lora_rank_rules`: a fixed rank, or a rule
that follows the singular values of each module, with a ceiling) and the options of the output,
the same as in a merge: `source_blocks` (the generation the LoRA was made for, else the stamp of
the file, else a guess from its blocks), `include_text_encoder`, `metadata` (by default `first`:
the metadata of the source, without what the resize makes false; see `core.lora_merge_metadata`),
`file_format`, `precision` (None keeps the type of the source) and `hash_sources`.

A resize never raises a rank: a module whose rank is below the one asked for keeps its own.
`as_merge_request` is the one-LoRA, strength 1, neutral weights, svd merge that does the work.
"""

from dataclasses import dataclass

from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.lora_format.model import LoraFileFormat
from anima_merger.core.lora_merge_errors import InvalidLoraMergeRequest
from anima_merger.core.lora_merge_request import (
    LoraMergeRequest,
    MergeEntry,
    MergeMode,
    MetadataMode,
)
from anima_merger.core.lora_rank_rules import RankRule
from anima_merger.core.precision import Precision


@dataclass(frozen=True)
class LoraResizeRequest:
    """The input and options of one LoRA resize; see the module text."""

    header: SafetensorsHeader
    rule: RankRule
    source_blocks: int | None = None
    include_text_encoder: bool = True
    metadata: MetadataMode = MetadataMode.FIRST
    file_format: LoraFileFormat = "kohya"
    precision: Precision | None = None
    hash_sources: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.rule, RankRule):
            raise InvalidLoraMergeRequest(
                f"the rank rule must be a RankRule, not {short_text(self.rule)}. Build it with "
                "RankRule(method, param, max_rank)"
            )
        merge = self.as_merge_request()  # the options are checked once, by the merge request
        object.__setattr__(self, "metadata", merge.metadata)

    def as_merge_request(self) -> LoraMergeRequest:
        """The merge of this one LoRA that gives the resized one."""
        return LoraMergeRequest(
            (MergeEntry(self.header, 1.0, None, self.source_blocks),),
            mode=MergeMode.SVD,
            rank_rule=self.rule,
            include_text_encoder=self.include_text_encoder,
            metadata=self.metadata,
            file_format=self.file_format,
            precision=self.precision,
            hash_sources=self.hash_sources,
        )
