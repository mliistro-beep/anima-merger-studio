"""Which generation a LoRA is remapped from.

Three possible origins, in this order. (1) The source given by the caller: it always wins, as long
as it is a known generation and holds the blocks of the file. (2) The remap stamp of the file
(`core.remap_stamp`), used only as a DEFAULT: it comes from an untrusted file, so it never
limits what the caller may give, and it never lowers the minimum the blocks of the file need
(a stamp below that minimum is ignored). (3) The smallest generation that holds the blocks of the
file, which is only a guess. Whenever the stamp decides or is overruled, the choice carries a
warning that says so and how to override it. Pure, no torch.
"""

from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.arch import GENERATIONS
from anima_merger.core.lora_format import IdentifiedLora
from anima_merger.core.messages import message
from anima_merger.core.remap_errors import InvalidSourceGeneration
from anima_merger.core.remap_lora_text import (
    assumed_source,
    first_source_assumed,
    stamp_decided,
    stamp_disagrees,
)
from anima_merger.core.remap_stamp import RemapStamp
from anima_merger.core.safety_types import Code, Finding, Reliability, messages, warning


@dataclass(frozen=True)
class SourceChoice:
    """The source generation, where it came from, and what the user has to be told."""

    blocks: int
    assumed: bool  # True: only the smallest generation that holds the blocks (a guess)
    from_stamp: bool  # True: the stamp of the file decided it
    keeps_history: bool  # True: the stamp's first generation still describes this file
    findings: tuple[Finding, ...]

    @property
    def warnings(self) -> tuple[str, ...]:
        """The messages of the findings, as the CLI prints them."""
        return messages(self.findings)


def resolve_source(
    path: Path, verdict: IdentifiedLora, given: int | None, stamp: RemapStamp | None
) -> SourceChoice:
    """The generation to map from (see the module text); InvalidSourceGeneration if `given` is
    not a known generation or is below what the blocks of the file need."""
    return resolve_source_from_floor(path, verdict.generation.blocks, given, stamp)


def resolve_source_from_floor(
    path: Path, floor: int, given: int | None, stamp: RemapStamp | None
) -> SourceChoice:
    """The same choice from the block count `floor` of the smallest generation that holds the
    blocks of the file, for callers that have no `IdentifiedLora` (the LoRA delta)."""
    if given is not None:
        _check_given(path, given, floor)
        if stamp is None:
            return SourceChoice(given, False, False, False, ())
        if given == stamp.to_blocks:
            return SourceChoice(given, False, False, True, _earlier_guess(stamp))
        disagrees = warning(
            Code.REMAP_STAMP_DISAGREES, stamp_disagrees(given, stamp), Reliability.TO_VERIFY
        )
        return SourceChoice(given, False, False, False, (disagrees,))
    if stamp is not None and stamp.to_blocks >= floor:
        decided = warning(Code.REMAP_SOURCE_FROM_STAMP, stamp_decided(stamp), Reliability.TO_VERIFY)
        return SourceChoice(stamp.to_blocks, False, True, True, (decided, *_earlier_guess(stamp)))
    assumed = warning(Code.REMAP_SOURCE_ASSUMED, assumed_source(floor), Reliability.TO_VERIFY)
    return SourceChoice(floor, True, False, False, (assumed,))


def _earlier_guess(stamp: RemapStamp) -> tuple[Finding, ...]:
    if not stamp.assumed:
        return ()
    return (
        warning(
            Code.REMAP_FIRST_SOURCE_ASSUMED, first_source_assumed(stamp), Reliability.TO_VERIFY
        ),
    )


def _check_given(path: Path, given: int, floor: int) -> None:
    known = ", ".join(str(blocks) for blocks in GENERATIONS)
    if isinstance(given, bool) or given not in GENERATIONS:
        raise InvalidSourceGeneration(
            message(
                path,
                f"{given} blocks matches no known Anima generation ({known} blocks)",
                "Give the block count of the generation this LoRA was made for",
            )
        )
    if given < floor:
        raise InvalidSourceGeneration(
            message(
                path,
                f"the source generation given is {given} blocks, but this LoRA has modules in "
                f"blocks that only a generation of {floor} blocks or more has",
                f"Give a source generation of {floor} blocks or more",
            )
        )
