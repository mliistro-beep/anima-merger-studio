"""What the Convert page may offer for a file, and why not the rest (no Qt).

Each function takes the facts read from the header of the file (`FileFacts`, None while nothing is
known) and returns one `Choice` per value, in the order of the list: allowed, or not with a reason
that says what is wrong and what to do. While the facts are not known everything is allowed (the
form check refuses the file itself). The same rules are used by the form check, so a value the
page cannot offer is also refused if it gets into the form some other way. Nothing is chosen for
the user: a value that stops fitting stays selected and the form check reports it.

Known gap, accepted: kohya to PEFT bakes the scale into the up matrices, which the core can do
only for F32, F16 and BF16; for a LoRA stored in F64 or F8 with a scale other than 1 the core
refuses when the job runs, and its message (what to do first) is shown in the result of the page.
"""

from dataclasses import dataclass
from typing import Final

from anima_merger.i18n import t
from anima_merger.viewmodel.convert_form import (
    AUTOMATIC,
    LORA_FORMATS,
    PRECISIONS,
    PREFIXES,
    TARGET_BLOCKS,
    ConvertOperation,
    InvalidConvertForm,
    parse_generation,
)
from anima_merger.viewmodel.model_summary import FileFacts

_DTYPE_OF: Final = {"fp32": "F32", "bf16": "BF16", "fp16": "F16", "fp8": "F8_E4M3"}
_LARGEST: Final = max(TARGET_BLOCKS)


@dataclass(frozen=True)
class Choice:
    value: str
    allowed: bool = True
    reason: str = ""  # why not, when it is not allowed


def allowed_values(choices: tuple[Choice, ...]) -> tuple[str, ...]:
    return tuple(choice.value for choice in choices if choice.allowed)


def find(choices: tuple[Choice, ...], value: str) -> Choice | None:
    """The choice for `value`, or None when the list does not have it."""
    return next((choice for choice in choices if choice.value == value), None)


def _no(value: str, reason: str) -> Choice:
    return Choice(value, False, reason)


def precision_choices(facts: FileFacts | None) -> tuple[Choice, ...]:
    """The precisions: fp8 is only for checkpoints, and a checkpoint already stored in one type
    has nothing to change to it."""
    found: list[Choice] = []
    for name in PRECISIONS:
        if facts is not None and facts.is_lora and name == "fp8":
            found.append(
                _no(
                    name,
                    t(
                        "fp8 is only for checkpoints: the values of a LoRA are small, and fp8 "
                        "would turn many of them into zero. Choose bf16, fp16 or fp32."
                    ),
                )
            )
        elif facts is not None and facts.float_dtypes == (_DTYPE_OF[name],):
            found.append(
                _no(
                    name,
                    t(
                        "This checkpoint is already stored in {name}, so there is nothing to "
                        "change. Choose another precision.",
                        name=name,
                    ),
                )
            )
        else:
            found.append(Choice(name))
    return tuple(found)


def format_choices(facts: FileFacts | None) -> tuple[Choice, ...]:
    """The LoRA formats: not the one the file has, and not PEFT for a LoRA with a text encoder
    part (it would be lost)."""
    found: list[Choice] = []
    for name in LORA_FORMATS:
        if facts is None or not facts.is_lora:
            found.append(Choice(name))
        elif facts.lora_format == name:
            found.append(
                _no(
                    name,
                    t(
                        "This LoRA is already in the {name} format. Choose the other format.",
                        name=name,
                    ),
                )
            )
        elif name == "peft" and facts.has_text_encoder:
            found.append(
                _no(
                    name,
                    t(
                        "This LoRA has a text encoder part, and a PEFT file cannot hold it: "
                        "converting would drop it and silently change what the LoRA does. Keep "
                        "it in the kohya format."
                    ),
                )
            )
        else:
            found.append(Choice(name))
    return tuple(found)


def prefix_choices(facts: FileFacts | None) -> tuple[Choice, ...]:
    """The key prefixes: not the one the checkpoint already has (nothing to do)."""
    return tuple(
        _no(
            name,
            # No full stop after {name}: every prefix ends with one ("net.").
            t(
                "This checkpoint already uses the prefix {name} Choose the other prefix.",
                name=name,
            ),
        )
        if facts is not None and facts.prefix == name
        else Choice(name)
        for name in PREFIXES
    )


def source_choices(facts: FileFacts | None) -> tuple[Choice, ...]:
    """The generation a LoRA was made for: Automatic, or one that holds its blocks."""
    found = [Choice(AUTOMATIC)]
    floor = facts.block_count if facts is not None else None
    for blocks in TARGET_BLOCKS:
        if floor is not None and blocks < floor:
            found.append(
                _no(
                    str(blocks),
                    t(
                        "This LoRA has modules in blocks that only a generation of {floor} "
                        "blocks or more has, so it cannot be made for {blocks}. Choose {floor} "
                        "or more, or Automatic.",
                        floor=floor,
                        blocks=blocks,
                    ),
                )
            )
        else:
            found.append(Choice(str(blocks)))
    return tuple(found)


def _source_of(facts: FileFacts | None, source_blocks: str) -> tuple[int | None, bool]:
    """The generation the remap goes from, and whether the stamp of an earlier remap decided it.
    The one chosen wins; else, as the core does (`resolve_source_from_floor`), the stamp when it
    is not below what the blocks of the file need, else the smallest generation that holds them.
    (None, False) when it is not known or the text is not a generation (the form check says it)."""
    try:
        chosen = parse_generation(source_blocks, "source-blocks", automatic_ok=True)
    except InvalidConvertForm:
        return None, False
    if chosen is not None:
        return chosen, False
    if facts is None or facts.block_count is None:
        return None, False
    stamp = facts.remap_stamp_to
    if stamp is not None and stamp >= facts.block_count:
        return stamp, True
    return facts.block_count, False


def blocks_choices(facts: FileFacts | None, source_blocks: str) -> tuple[Choice, ...]:
    """The generations to go to: larger than the source."""
    source, stamped = _source_of(facts, source_blocks)
    return tuple(
        _no(str(blocks), _not_larger(blocks, source, stamped=stamped))
        if source is not None and blocks <= source
        else Choice(str(blocks))
        for blocks in TARGET_BLOCKS
    )


def _not_larger(blocks: int, source: int, *, stamped: bool) -> str:
    """Why a target generation is refused: it is not larger than the source."""
    if stamped:
        return t(
            "{blocks} blocks is not larger than {source} blocks, the generation this LoRA was "
            "already remapped to: a remap only goes to a larger one. Choose a larger target, "
            'or, if that stamp is wrong, set "Made for" in Advanced mode.',
            blocks=blocks,
            source=source,
        )
    return t(
        "{blocks} blocks is not larger than the generation the LoRA is made for ({source} "
        "blocks): a remap only goes to a larger one. Choose a larger target.",
        blocks=blocks,
        source=source,
    )


def _nothing_left(choices: tuple[Choice, ...]) -> str:
    return " ".join([t("No format is left to convert to."), *(choice.reason for choice in choices)])


def _remap_reason(facts: FileFacts) -> str | None:
    if not facts.is_lora:
        return t(
            "A checkpoint is not remapped on its own: its new blocks would only be copies of "
            "old ones, and a model with copies is not a real larger model. To get a larger "
            "checkpoint, merge it with a larger one in the Merge page, with the larger one as "
            "model A."
        )
    return lora_remap_reason(facts.block_count)


def lora_remap_reason(block_count: int | None) -> str | None:
    """Why a LoRA that needs `block_count` blocks (None: not known) cannot go to a larger
    generation, or None when it can."""
    if block_count is None:
        return t(
            "The blocks of this LoRA could not be worked out (it has no transformer part), so "
            "it cannot be moved to another generation. Choose a LoRA that has them."
        )
    if block_count >= _LARGEST:
        return t(
            "This LoRA already reaches the largest generation ({largest} blocks), so there is "
            "no larger one to move it to.",
            largest=_LARGEST,
        )
    return None


def operation_choices(facts: FileFacts | None) -> tuple[Choice, ...]:
    """The operations the file allows, each with the reason when it does not."""
    if facts is None:
        return tuple(Choice(operation.value) for operation in ConvertOperation)
    found = [Choice(ConvertOperation.PRECISION.value)]  # three of four precisions are left
    if not facts.is_lora:
        found.append(
            _no(
                ConvertOperation.LORA_FORMAT.value,
                t(
                    "Changing the format is only for LoRA files, and this file is a checkpoint. "
                    "Choose another operation."
                ),
            )
        )
    else:
        formats = format_choices(facts)
        found.append(
            Choice(ConvertOperation.LORA_FORMAT.value)
            if allowed_values(formats)
            else _no(
                ConvertOperation.LORA_FORMAT.value,
                _nothing_left(formats),
            )
        )
    if facts.is_lora:
        found.append(
            _no(
                ConvertOperation.PREFIX.value,
                t(
                    "The key prefix is about checkpoints, and this file is a LoRA. Choose "
                    "another operation."
                ),
            )
        )
    else:
        found.append(Choice(ConvertOperation.PREFIX.value))
    reason = _remap_reason(facts)
    found.append(
        Choice(ConvertOperation.REMAP.value)
        if reason is None
        else _no(ConvertOperation.REMAP.value, reason)
    )
    return tuple(found)
