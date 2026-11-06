"""Recognize the checkpoint and the LoRAs of a bake and make a `LoraSource` for each.

The generation a LoRA was made for is chosen like the `remap` command does (the one given, else
the remap stamp of the file, else the smallest generation that holds its blocks, flagged as a
guess). Then:

- made for the checkpoint's generation: the LoRA is read against the checkpoint's profile;
- made for fewer blocks: its blocks are moved in memory with the manifests of the `remap` command
  (`LoraSource.remapped`, which leaves the `MemoryRemap` marker the index checks);
- made for more blocks: no source is made (`PreparedLora.source` is None) and `check_bake`
  reports an error, because a LoRA cannot be remapped down.
"""

from dataclasses import dataclass

from anima_merger.core.arch import GENERATIONS, detect_anima
from anima_merger.core.io import refuse_scaled_fp8
from anima_merger.core.lora_apply_errors import LoraNotUsable
from anima_merger.core.lora_apply_request import BakeRequest, LoraEntry
from anima_merger.core.lora_delta_source import LoraSource
from anima_merger.core.lora_format import IdentifiedLora, identify_lora, parse_lora
from anima_merger.core.remap_lora_source import SourceChoice, resolve_source
from anima_merger.core.remap_stamp import read_stamp
from anima_merger.core.safety import LoadedCheckpoint


@dataclass(frozen=True, eq=False)
class PreparedLora:
    """A LoRA of the request, recognized: how it reads, where it comes from, and its source."""

    entry: LoraEntry
    identified: IdentifiedLora  # as the file reads: its generation is the smallest that fits
    origin: SourceChoice  # the generation it was made for, and how that was decided
    source: LoraSource | None  # None when it was made for more blocks than the checkpoint
    remapped: bool  # True when its blocks are moved in memory

    @property
    def made_for(self) -> int:
        return self.origin.blocks

    @property
    def as_stated(self) -> IdentifiedLora:
        """The LoRA with the generation it was made for (the stated or stamped one)."""
        return IdentifiedLora(self.identified.parsed, GENERATIONS[self.origin.blocks])


@dataclass(frozen=True, eq=False)
class Prepared:
    """The recognized checkpoint and LoRAs of a request."""

    checkpoint: LoadedCheckpoint
    loras: tuple[PreparedLora, ...]

    @property
    def sources(self) -> tuple[LoraSource, ...] | None:
        """The sources in request order; None when some LoRA cannot be used."""
        found: list[LoraSource] = []
        for item in self.loras:
            if item.source is None:
                return None
            found.append(item.source)
        return tuple(found)


def prepare(request: BakeRequest) -> Prepared:
    """Recognize the inputs of `request`.

    Raises ScaledFp8File (a ComfyUI "fp8 scaled" checkpoint), the errors of `detect_anima` (a
    LoRA given as the checkpoint is LoraNotCheckpoint), LoraNotUsable (a file that is not an
    Anima LoRA this version can apply), InvalidSourceGeneration (a generation given that is
    unknown or below what the blocks need) and BlockCountMismatch (weights made for another
    generation than the checkpoint's).
    """
    refuse_scaled_fp8(request.checkpoint)
    loaded = LoadedCheckpoint(detect_anima(request.checkpoint), request.checkpoint)
    loras = tuple(_prepare_lora(entry, loaded) for entry in request.loras)
    return Prepared(loaded, loras)


def _prepare_lora(entry: LoraEntry, loaded: LoadedCheckpoint) -> PreparedLora:
    model = loaded.model
    entry.weights.ensure_for(model.profile)
    verdict = identify_lora(entry.header)
    if not isinstance(verdict, IdentifiedLora):
        raise LoraNotUsable(str(verdict.error)) from verdict.error
    stamp, _ = read_stamp(verdict.parsed.metadata)
    origin = resolve_source(entry.header.path, verdict, entry.source_blocks, stamp)
    blocks = model.block_count
    if origin.blocks > blocks:
        return PreparedLora(entry, verdict, origin, None, remapped=False)
    if origin.blocks < blocks:
        source = LoraSource.remapped(
            entry.header,
            verdict.parsed,
            entry.strength,
            entry.weights,
            model.profile,
            source_blocks=entry.source_blocks,
        )
        return PreparedLora(entry, verdict, origin, source, remapped=True)
    parsed = parse_lora(entry.header, model.profile)
    source = LoraSource.of(
        entry.header,
        parsed,
        entry.strength,
        entry.weights,
        mapped_blocks=blocks,
        source_blocks=entry.source_blocks,
    )
    return PreparedLora(entry, verdict, origin, source, remapped=False)
