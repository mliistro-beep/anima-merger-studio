"""Recognize the LoRAs of a merge and make a `LoraSource` for each, all on one target generation.

The generation each LoRA was made for is chosen like the `remap` command does (the one given,
else the remap stamp of the file, else the smallest generation that holds its blocks, flagged as
a guess). The merge ends up in the largest of them, so no LoRA is ever made for more blocks than
the target:

- made for the target generation: the LoRA is read against the target profile;
- made for fewer blocks: its blocks are moved in memory with the manifests of the `remap`
  command (`LoraSource.remapped`), which gives the same modules as merging the file `remap`
  writes.

There is no checkpoint here: the target profile is the one of the target generation, plain
(without a variant). Block weights of an entry must be for that generation.
"""

from dataclasses import dataclass

from anima_merger.core.arch import GENERATIONS, ArchProfile, build_profile
from anima_merger.core.lora_delta_source import LoraSource
from anima_merger.core.lora_format import IdentifiedLora, identify_lora, parse_lora
from anima_merger.core.lora_merge_errors import LoraNotMergeable
from anima_merger.core.lora_merge_request import LoraMergeRequest, MergeEntry
from anima_merger.core.remap_lora_source import SourceChoice, resolve_source
from anima_merger.core.remap_stamp import read_stamp
from anima_merger.core.weights import BlockWeights


@dataclass(frozen=True, eq=False)
class PreparedMergeLora:
    """A LoRA of the request, recognized: how it reads, where it comes from, and its source."""

    entry: MergeEntry
    identified: IdentifiedLora  # as the file reads: its generation is the smallest that fits
    origin: SourceChoice  # the generation it was made for, and how that was decided
    source: LoraSource  # its modules read against the target generation
    remapped: bool  # True when its blocks are moved in memory

    @property
    def made_for(self) -> int:
        return self.origin.blocks

    @property
    def as_stated(self) -> IdentifiedLora:
        """The LoRA with the generation it was made for (the stated or stamped one)."""
        return IdentifiedLora(self.identified.parsed, GENERATIONS[self.origin.blocks])


@dataclass(frozen=True, eq=False)
class PreparedMerge:
    """The recognized LoRAs of a request and the generation they are merged in."""

    loras: tuple[PreparedMergeLora, ...]
    profile: ArchProfile

    @property
    def target_blocks(self) -> int:
        return self.profile.generation.blocks


def prepare_merge(request: LoraMergeRequest) -> PreparedMerge:
    """Recognize the inputs of `request`.

    Raises LoraNotMergeable (a file that is not an Anima LoRA this version can merge: a
    checkpoint, a LoRA past the supported generations, a variant such as LoHa), the errors of
    reading the LoRA (LoraFormatError subclasses), InvalidSourceGeneration (a generation given
    that is unknown or below what the blocks need) and BlockCountMismatch (block weights made
    for another generation than the one the merge ends up in).
    """
    identified = [_identify(entry) for entry in request.loras]
    origins = [
        resolve_source(
            entry.header.path, verdict, entry.source_blocks, read_stamp(verdict.parsed.metadata)[0]
        )
        for entry, verdict in zip(request.loras, identified, strict=True)
    ]
    profile = build_profile(GENERATIONS[max(origin.blocks for origin in origins)])
    loras = tuple(
        _prepare_lora(entry, verdict, origin, profile)
        for entry, verdict, origin in zip(request.loras, identified, origins, strict=True)
    )
    return PreparedMerge(loras, profile)


def _identify(entry: MergeEntry) -> IdentifiedLora:
    verdict = identify_lora(entry.header)
    if not isinstance(verdict, IdentifiedLora):
        raise LoraNotMergeable(str(verdict.error)) from verdict.error
    return verdict


def _prepare_lora(
    entry: MergeEntry, verdict: IdentifiedLora, origin: SourceChoice, profile: ArchProfile
) -> PreparedMergeLora:
    weights = BlockWeights(profile) if entry.weights is None else entry.weights
    weights.ensure_for(profile)
    if origin.blocks < profile.generation.blocks:
        source = LoraSource.remapped(
            entry.header,
            verdict.parsed,
            entry.strength,
            weights,
            profile,
            source_blocks=entry.source_blocks,
        )
        return PreparedMergeLora(entry, verdict, origin, source, remapped=True)
    parsed = parse_lora(entry.header, profile)
    source = LoraSource.of(
        entry.header,
        parsed,
        entry.strength,
        weights,
        mapped_blocks=profile.generation.blocks,
        source_blocks=entry.source_blocks,
    )
    return PreparedMergeLora(entry, verdict, origin, source, remapped=False)
