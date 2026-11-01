"""The kinds of file the inspector tells apart, and the stable group names built from them.

A kind says what the file is; a group is a short string that summaries and the CSV export count
by. Group names never change once released. LoRA groups are the format plus the features the
file has, in alphabetical order, joined with "+": `kohya`, `kohya+adaln`, `kohya+te`,
`peft+adaln`, `kohya+adaln+te`, `kohya+adaln+extra+te`; a LoRA of a larger generation (it has a
block past the 28-block ones) ends with its block count: `kohya-40`, `kohya+adaln-52`. Anima
checkpoints are `checkpoint-<blocks>` (plus `-<variant>`). Files of a generation this version
cannot use: `unsupported-<blocks>` (checkpoints of an unknown block count) and
`unsupported-lora-<blocks>` or `unsupported-lora-unknown` (LoRAs with blocks past 51).
"""

from enum import StrEnum

from anima_merger.core.lora_format import LoraFileFormat


class FileKind(StrEnum):
    CHECKPOINT = "checkpoint"  # an Anima checkpoint this version can work with
    LORA = "lora"  # a plain LoRA that fits the Anima 28-block profile
    TEXT_ENCODER = "text_encoder"  # the Qwen3 0.6B text encoder of Anima
    UNSUPPORTED_GENERATION = (
        "unsupported_generation"  # Anima checkpoint of an unknown block count, LoRA past 51
    )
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


def lora_group(
    file_format: LoraFileFormat,
    *,
    adaln: bool,
    text_encoder: bool,
    extra: bool,
    blocks: int | None = None,
) -> str:
    """The format and the sorted features of a LoRA, joined with "+".

    `blocks` is given for a LoRA of a generation other than the base one: it ends the group
    (`kohya+adaln-40`), so counts by group keep the generations apart.
    """
    features = lora_features(adaln=adaln, text_encoder=text_encoder, extra=extra)
    group = "+".join([file_format, *features])
    return group if blocks is None else f"{group}-{blocks}"
