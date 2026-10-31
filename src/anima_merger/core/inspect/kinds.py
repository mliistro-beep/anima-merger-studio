"""The kinds of file the inspector tells apart, and the stable group names built from them.

A kind says what the file is; a group is a short string that summaries and the CSV export count
by. Group names never change once released. LoRA groups are the format plus the features the
file has, in alphabetical order, joined with "+": `kohya`, `kohya+adaln`, `kohya+te`,
`peft+adaln`, `kohya+adaln+te`, `kohya+adaln+extra+te`. Anima files of a generation this version
cannot use: `unsupported-<blocks>` (checkpoints) and `unsupported-lora-<blocks>` or
`unsupported-lora-unknown` (LoRAs).
"""

from enum import StrEnum

from anima_merger.core.lora_format import LoraFileFormat


class FileKind(StrEnum):
    CHECKPOINT = "checkpoint"  # an Anima checkpoint this version can work with
    LORA = "lora"  # a plain LoRA that fits the Anima 28-block profile
    TEXT_ENCODER = "text_encoder"  # the Qwen3 0.6B text encoder of Anima
    UNSUPPORTED_GENERATION = "unsupported_generation"  # Anima checkpoint or LoRA, 40/52 blocks...
    NOT_ANIMA = "not_anima"  # another model (Flux, SDXL, Z-Image...) or a LoRA for one
    LORA_REJECTED = "lora_rejected"  # a LoRA for Anima that cannot be used (LoHa, damaged...)
    CHECKPOINT_REJECTED = "checkpoint_rejected"  # an Anima checkpoint that is broken
    UNREADABLE = "unreadable"  # not a safetensors file, or it could not be read


GROUP_TEXT_ENCODER = "text-encoder-qwen3-0.6b"
GROUP_NOT_ANIMA = "not-anima"
GROUP_UNREADABLE = "unreadable"
GROUP_LORA_REJECTED = "lora-rejected"
GROUP_CHECKPOINT_REJECTED = "checkpoint-rejected"

FEATURE_ADALN = "adaln"  # the LoRA trains the adaLN modulation of the blocks
FEATURE_EXTRA = "extra"  # modules outside the main blocks (llm_adapter, embedders, final_layer)
FEATURE_TEXT_ENCODER = "te"  # the LoRA has a text encoder part


def checkpoint_group(blocks: int, variant: str | None) -> str:
    """`checkpoint-28`, or `checkpoint-28-<variant>` for a file with a variant."""
    base = f"checkpoint-{blocks}"
    return base if variant is None else f"{base}-{variant}"


def unsupported_group(blocks: int) -> str:
    """`unsupported-<blocks>` for an Anima file this version cannot use."""
    return f"unsupported-{blocks}"


def unsupported_lora_group(blocks: int | None) -> str:
    """`unsupported-lora-<blocks>`, or `unsupported-lora-unknown` past every known generation."""
    return f"unsupported-lora-{'unknown' if blocks is None else blocks}"


def lora_features(*, adaln: bool, text_encoder: bool, extra: bool) -> list[str]:
    """The names of the features a LoRA has, in alphabetical order (the order of its group)."""
    return sorted(
        name
        for name, present in (
            (FEATURE_ADALN, adaln),
            (FEATURE_EXTRA, extra),
            (FEATURE_TEXT_ENCODER, text_encoder),
        )
        if present
    )


def lora_group(file_format: LoraFileFormat, *, adaln: bool, text_encoder: bool, extra: bool) -> str:
    """The format and the sorted features of a LoRA, joined with "+"."""
    features = lora_features(adaln=adaln, text_encoder=text_encoder, extra=extra)
    return "+".join([file_format, *features])
