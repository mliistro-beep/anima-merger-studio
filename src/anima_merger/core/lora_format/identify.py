"""identify_lora: the one place that decides what a LoRA file is.

Only the header and the alpha scalars are read, never the weights. The file is read against the
base generation (28 blocks); if it has modules in a block past it, against the smallest known
generation that has that block (its generation is the one of its highest block). Every expected
failure is a verdict, nothing expected is raised:

- IdentifiedLora: the LoRA, parsed, with its generation.
- BeyondSupportedLora: modules in blocks of a generation this version cannot use, or of none.
- NotAnimaLora: a LoRA of another model (no Anima module at all).
- RejectedLora: an Anima LoRA that is damaged, of another type, mixed or unreadable.

Known limit: the generation is only a lower bound. A LoRA made for 40 or 52 blocks that only
touches blocks under 28 looks like a 28-block one, because nothing in the file says otherwise.
"""

from dataclasses import dataclass

from anima_merger.core.arch import (
    GENERATIONS,
    GenerationSpec,
    build_profile,
    generation_containing_block,
    lora_generation,
)
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.lora_format.errors import (
    LoraBlockOutOfRange,
    LoraFormatError,
    LoraKeyMismatch,
    MixedLoraFormats,
    UnsupportedLoraType,
)
from anima_merger.core.lora_format.model import ParsedLora
from anima_merger.core.lora_format.parse import parse_lora
from anima_merger.core.lora_format.recognize import count_anima_modules
from anima_merger.core.messages import message


@dataclass(frozen=True)
class IdentifiedLora:
    """A LoRA that was read; `generation` is the smallest known one that holds its blocks."""

    parsed: ParsedLora
    generation: GenerationSpec


@dataclass(frozen=True)
class BeyondSupportedLora:
    """Modules in blocks past what this version supports.

    `generation` is the smallest known generation with the highest block (None: past the largest
    known one). `error` is what to show; with no generation its message is the "past the largest
    known generation" one.
    """

    error: LoraBlockOutOfRange
    generation: GenerationSpec | None


@dataclass(frozen=True)
class NotAnimaLora:
    """A LoRA of another model: no module of it resolves to an Anima target."""

    error: LoraFormatError


@dataclass(frozen=True)
class RejectedLora:
    """An Anima LoRA that cannot be used: damaged, of another type, mixed, or changed on disk."""

    error: LoraFormatError | FileChanged | OSError


LoraIdentity = IdentifiedLora | BeyondSupportedLora | NotAnimaLora | RejectedLora


def identify_lora(header: SafetensorsHeader) -> LoraIdentity:
    """What the file is as a LoRA, from its header and alpha scalars."""
    generation = lora_generation()
    # Ends: a block out of range is at or past the end of this generation, so `larger` always has
    # more blocks, and the table of generations is finite.
    while True:
        profile = build_profile(generation)
        try:
            parsed = parse_lora(header, profile)
        except LoraBlockOutOfRange as exc:
            larger = generation_containing_block(exc.highest_block)
            if larger is None or not larger.supported:
                return _beyond(header, exc, larger)
            generation = larger
        except (LoraKeyMismatch, UnsupportedLoraType, MixedLoraFormats) as exc:
            # A LoRA of another model has no Anima module at all, while an Anima LoRA that is
            # damaged, of another type or with a few strays still has some. Counting reads
            # only key names, so it cannot fail.
            if count_anima_modules(header, profile) == 0:
                return NotAnimaLora(exc)
            return RejectedLora(exc)
        except (LoraFormatError, FileChanged, OSError) as exc:
            return RejectedLora(exc)
        else:
            return IdentifiedLora(parsed, generation)


def _beyond(
    header: SafetensorsHeader, exc: LoraBlockOutOfRange, generation: GenerationSpec | None
) -> BeyondSupportedLora:
    if generation is None:
        exc = LoraBlockOutOfRange(_beyond_message(header, exc.highest_block), exc.highest_block)
    return BeyondSupportedLora(exc, generation)


def _beyond_message(header: SafetensorsHeader, highest_block: int) -> str:
    """What the user reads for a LoRA with a block past the largest known generation."""
    largest = max(GENERATIONS.values(), key=lambda g: g.blocks)
    return message(
        header.path,
        f"this LoRA has modules in block {highest_block}, but the largest known Anima "
        f"generation is {largest.label} with {largest.blocks} blocks (0 to {largest.blocks - 1})",
        "It is probably not an Anima LoRA, or it is for a generation this app does not know. "
        "Use a LoRA made for a known generation",
    )
