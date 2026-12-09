"""Move a LoRA to a larger Anima generation by renaming the blocks of its modules.

See `remap_lora`. Needs torch (through `core.remap_write`).
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.arch import GENERATIONS, build_profile, manifest_between
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_format import IdentifiedLora, identify_lora
from anima_merger.core.messages import message
from anima_merger.core.precision import LEGACY_HASH_KEY, without_hashes
from anima_merger.core.remap_errors import (
    LoraNotRemappable,
    NothingToRemap,
)
from anima_merger.core.remap_lora_names import highest_block, lora_key_names
from anima_merger.core.remap_lora_source import SourceChoice, resolve_source
from anima_merger.core.remap_lora_text import (
    UNREADABLE_STAMP,
    nothing_to_do_by_stamp,
    reach_finding,
)
from anima_merger.core.remap_stamp import RemapStamp, read_stamp, with_stamp
from anima_merger.core.remap_write import write_renamed
from anima_merger.core.safety_types import Code, Finding, messages, warning


@dataclass(frozen=True)
class LoraRemapResult:
    """The file written, the generations used, and what the user has to be told."""

    path: Path
    findings: tuple[Finding, ...]
    source_blocks: int
    target_blocks: int

    @property
    def warnings(self) -> tuple[str, ...]:
        """The messages of the findings, as the CLI prints them."""
        return messages(self.findings)


def remap_lora(
    header: SafetensorsHeader,
    dest: str | Path,
    target_blocks: int,
    *,
    source_blocks: int | None = None,
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> LoraRemapResult:
    """Write the LoRA of `header` to the new file `dest`, made for `target_blocks` blocks.

    Only the block numbers in the key names change; every tensor is copied as it is (names built
    from the profile of the target generation, see `remap_lora_names`). The source generation is
    chosen by `remap_lora_source.resolve_source`: the one given, else the remap stamp of the file,
    else the smallest generation that holds its blocks (a guess, recorded as such).

    Metadata: copied, `sshs_legacy_hash` removed (it covers the header), and the remap stamp
    added. The other entries (`ss_network_*`, `modelspec.*`, `ss_base_model_version`...) are NOT
    updated by a remap and say what the training tool wrote. The result gives no warning about
    that: it is a note here, nothing in them is read by the loaders.

    Refused before anything is written: a file that is not a plain Anima LoRA
    (LoraNotRemappable), a source that is unknown or below what the blocks need
    (InvalidSourceGeneration), the same generation (NothingToRemap), a target with fewer blocks
    (CannotRemapDown) or unknown (UnknownBlockCount). `protected`, `progress`, `cancel` and the
    writer errors are those of `remap_write.write_renamed`.
    """
    verdict = identify_lora(header)
    if not isinstance(verdict, IdentifiedLora):
        raise LoraNotRemappable(str(verdict.error)) from verdict.error
    stamp, unreadable = read_stamp(header.metadata)
    choice = resolve_source(header.path, verdict, source_blocks, stamp)
    source = choice.blocks
    if source == target_blocks:
        raise NothingToRemap(_nothing_to_do(header.path, choice, stamp, target_blocks))
    manifest = manifest_between(source, target_blocks)
    reach = highest_block(verdict.parsed, manifest)
    names = lora_key_names(verdict.parsed, manifest, build_profile(GENERATIONS[target_blocks]))
    written = write_renamed(
        header,
        names,
        dest,
        metadata=_metadata(header.metadata, stamp, choice, target_blocks),
        protected=protected,
        progress=progress,
        cancel=cancel,
    )
    findings = _findings(unreadable, choice, reach, target_blocks)
    return LoraRemapResult(written, findings, source, target_blocks)


def _nothing_to_do(path: Path, choice: SourceChoice, stamp: RemapStamp | None, target: int) -> str:
    why = (
        nothing_to_do_by_stamp(stamp)
        if choice.from_stamp and stamp is not None
        else f"this LoRA is already taken to be made for {target} blocks"
    )
    advice = "Use the file as it is, or choose a larger target"
    if choice.from_stamp:
        advice += ". If the stamp is wrong, give source_blocks: it overrides the stamp"
    return message(path, why, f"There is nothing to do. {advice}")


def _metadata(
    metadata: Mapping[str, str], stamp: RemapStamp | None, choice: SourceChoice, target: int
) -> dict[str, str]:
    """The metadata copied, without the legacy hash (it covers the header, which changed), and
    stamped with the first source generation. The hashes of the data stay true: the tensor
    bytes and their order are the source's."""
    if stamp is not None and choice.keeps_history:
        new = RemapStamp(stamp.from_blocks, target, stamp.assumed)
    else:
        new = RemapStamp(choice.blocks, target, choice.assumed)
    return with_stamp(without_hashes(metadata, [LEGACY_HASH_KEY]), new)


def _findings(
    unreadable_stamp: bool, choice: SourceChoice, reach: int | None, target: int
) -> tuple[Finding, ...]:
    found = [
        warning(Code.REMAP_STAMP_UNREADABLE, UNREADABLE_STAMP) if unreadable_stamp else None,
        *choice.findings,
        reach_finding(reach, target),
    ]
    return tuple(finding for finding in found if finding is not None)
