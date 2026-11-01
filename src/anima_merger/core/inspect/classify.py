"""inspect_file: read the header of one file and say what it is.

Only headers and the LoRA alpha scalars are read, never tensor weights. Every failure that a
user can run into becomes a report; nothing expected is raised.
"""

import os
from pathlib import Path

from anima_merger.core.arch import (
    GENERATIONS,
    ArchitectureError,
    GenerationSpec,
    LoraNotCheckpoint,
    NotAnimaModel,
    UnsupportedGeneration,
    build_profile,
    detect_anima,
    generation_containing_block,
    lora_generation,
    text_encoder_matches,
)
from anima_merger.core.inspect.kinds import (
    GROUP_CHECKPOINT_REJECTED,
    GROUP_LORA_REJECTED,
    GROUP_NOT_ANIMA,
    GROUP_TEXT_ENCODER,
    GROUP_UNREADABLE,
    FileKind,
    checkpoint_group,
    lora_group,
    unsupported_group,
    unsupported_lora_group,
)
from anima_merger.core.inspect.report import CheckpointDetail, FileReport, LoraDetail
from anima_merger.core.io import SafetensorsHeader, SafetensorsHeaderError, read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.lora_format import (
    LoraBlockOutOfRange,
    LoraFormatError,
    LoraKeyMismatch,
    MixedLoraFormats,
    ParsedLora,
    UnsupportedLoraType,
    count_anima_modules,
    parse_lora,
)
from anima_merger.core.messages import message


def inspect_file(path: str | os.PathLike[str]) -> FileReport:
    """The report of one file; never raises for a file that is missing, damaged or foreign."""
    file_path = Path(path).absolute()
    try:
        header = read_header(file_path)
    except (SafetensorsHeaderError, OSError) as exc:
        return FileReport(
            path=file_path,
            size_bytes=_size_of(file_path),
            tensor_count=None,
            kind=FileKind.UNREADABLE,
            group=GROUP_UNREADABLE,
            error_type=type(exc).__name__,
            message=str(exc),
        )
    return _classify(header)


def _size_of(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _report(
    header: SafetensorsHeader,
    kind: FileKind,
    group: str,
    *,
    exc: Exception | None = None,
    checkpoint: CheckpointDetail | None = None,
    lora: LoraDetail | None = None,
) -> FileReport:
    """A report of an opened file; `exc` makes it a problem report (error class and message)."""
    return FileReport(
        path=header.path,
        size_bytes=header.file_size,
        tensor_count=len(header.tensors),
        kind=kind,
        group=group,
        error_type=None if exc is None else type(exc).__name__,
        message=None if exc is None else str(exc),
        checkpoint=checkpoint,
        lora=lora,
    )


def _dtypes(header: SafetensorsHeader) -> tuple[str, ...]:
    return tuple(sorted({info.dtype for info in header.tensors.values()}))


def _classify(header: SafetensorsHeader) -> FileReport:
    try:
        model = detect_anima(header)
    except UnsupportedGeneration as exc:
        return _unsupported(header, exc)
    except LoraNotCheckpoint:
        return _classify_lora(header)
    except NotAnimaModel as exc:
        if text_encoder_matches({name: info.shape for name, info in header.tensors.items()}):
            return _report(header, FileKind.TEXT_ENCODER, GROUP_TEXT_ENCODER)
        return _report(header, FileKind.NOT_ANIMA, GROUP_NOT_ANIMA, exc=exc)
    except ArchitectureError as exc:
        return _report(header, FileKind.CHECKPOINT_REJECTED, GROUP_CHECKPOINT_REJECTED, exc=exc)
    variant = None if model.variant is None else model.variant.name
    detail = CheckpointDetail(
        model.block_count, model.generation, variant, model.prefix, model.dtypes
    )
    return _report(
        header, FileKind.CHECKPOINT, checkpoint_group(model.block_count, variant), checkpoint=detail
    )


def _unsupported(header: SafetensorsHeader, exc: UnsupportedGeneration) -> FileReport:
    detail = CheckpointDetail(exc.block_count, exc.generation, exc.variant, None, _dtypes(header))
    group = unsupported_group(exc.block_count)
    return _report(header, FileKind.UNSUPPORTED_GENERATION, group, exc=exc, checkpoint=detail)


def _unsupported_lora(header: SafetensorsHeader, exc: LoraBlockOutOfRange) -> FileReport:
    """A LoRA with modules in blocks past the supported generation, named by the smallest known
    generation that has the highest of them."""
    generation = generation_containing_block(exc.highest_block)
    blocks = None if generation is None else generation.blocks
    name = None if generation is None else generation.name
    detail = CheckpointDetail(blocks, name, None, None, _dtypes(header))
    group = unsupported_lora_group(blocks)
    if generation is None:
        exc = LoraBlockOutOfRange(_beyond_message(header, exc.highest_block), exc.highest_block)
    return _report(header, FileKind.UNSUPPORTED_GENERATION, group, exc=exc, checkpoint=detail)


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


def _classify_lora(
    header: SafetensorsHeader, generation: GenerationSpec | None = None
) -> FileReport:
    """Read the LoRA against the base generation; if it has a block past it, against the
    smallest generation that has that block (its generation is the one of its highest block).

    Known limit: this is only a lower bound. A LoRA made for 40 or 52 blocks that only touches
    blocks under 28 looks like a 28-block one, because nothing in the file says otherwise.
    """
    base = lora_generation()
    generation = base if generation is None else generation
    profile = build_profile(generation)
    try:
        parsed = parse_lora(header, profile)
    except LoraBlockOutOfRange as exc:
        larger = generation_containing_block(exc.highest_block)
        if larger is None or not larger.supported:
            return _unsupported_lora(header, exc)
        return _classify_lora(header, larger)
    except (LoraKeyMismatch, UnsupportedLoraType, MixedLoraFormats) as exc:
        # A LoRA of another model has no Anima module at all, while an Anima LoRA that is
        # damaged, of another type or with a few strays still has some. Counting reads
        # only key names, so it cannot fail.
        if count_anima_modules(header, profile) == 0:
            return _report(header, FileKind.NOT_ANIMA, GROUP_NOT_ANIMA, exc=exc)
        return _report(header, FileKind.LORA_REJECTED, GROUP_LORA_REJECTED, exc=exc)
    except (LoraFormatError, FileChanged, OSError) as exc:
        return _report(header, FileKind.LORA_REJECTED, GROUP_LORA_REJECTED, exc=exc)
    detail = _lora_detail(parsed, generation)
    group = lora_group(
        detail.file_format,
        adaln=detail.has_adaln,
        text_encoder=detail.text_encoder_modules > 0,
        extra=detail.has_extra_modules,
        blocks=None if generation is base else generation.blocks,
    )
    return _report(header, FileKind.LORA, group, lora=detail)


def _lora_detail(parsed: ParsedLora, generation: GenerationSpec) -> LoraDetail:
    modules = (*parsed.modules, *parsed.text_encoder_modules)
    has_blocks = any(m.target.block is not None for m in parsed.modules)
    ranks = [m.rank for m in modules]
    scales = [m.scale for m in modules]
    return LoraDetail(
        file_format=parsed.file_format,
        dit_modules=len(parsed.modules),
        text_encoder_modules=len(parsed.text_encoder_modules),
        rank_min=min(ranks, default=0),
        rank_max=max(ranks, default=0),
        scale_min=min(scales, default=0.0),
        scale_max=max(scales, default=0.0),
        has_adaln="adaln" in parsed.components,
        has_extra_modules=any(m.target.block is None for m in parsed.modules),
        metadata_alpha=parsed.metadata_alpha,
        metadata_alpha_unreadable=parsed.metadata_alpha_unreadable,
        metadata_alpha_disagrees=parsed.metadata_alpha_disagrees,
        min_blocks=generation.blocks if has_blocks else None,
        min_generation=generation.name if has_blocks else None,
    )
