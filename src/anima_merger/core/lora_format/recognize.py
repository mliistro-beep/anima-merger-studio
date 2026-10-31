"""Tell whether a LoRA file has anything for Anima at all, from its header alone."""

from collections.abc import Mapping

from anima_merger.core.arch import (
    KOHYA_TE_PREFIX,
    KOHYA_UNET_PREFIX,
    PEFT_DIT_PREFIX,
    ArchProfile,
    LoraTarget,
    TextEncoderProfile,
    build_text_encoder_profile,
)
from anima_merger.core.io import SafetensorsHeader

_KOHYA_DIT_START = f"{KOHYA_UNET_PREFIX}_"
_KOHYA_TE_START = f"{KOHYA_TE_PREFIX}_"


def _peft_module(rest: str, table: Mapping[str, LoraTarget]) -> str | None:
    """The module path a PEFT key starts with (the key may end in any role or variant)."""
    parts = rest.split(".")
    return next((m for i in range(1, len(parts) + 1) if (m := ".".join(parts[:i])) in table), None)


def count_anima_modules(
    header: SafetensorsHeader,
    profile: ArchProfile,
    text_encoder: TextEncoderProfile | None = None,
) -> int:
    """How many modules of the file resolve to a target of `profile` or of its text encoder.

    Only the names of the keys are looked at, so it works on any file: LoHa, LoKr, DoRA, mixed
    formats and unknown keys never raise. Keys that match nothing are not counted: 0 means the
    file is a LoRA of another model (Flux, SDXL...), more than 0 with a failing `parse_lora`
    means an Anima LoRA that is damaged, of a type this version cannot read, or does not fit.
    """
    te_profile = build_text_encoder_profile() if text_encoder is None else text_encoder
    modules: set[str] = set()
    for key in header.tensors:
        name = key.partition(".")[0]
        if key.startswith(_KOHYA_DIT_START):
            if name in profile.lora_by_kohya:
                modules.add(name)
        elif key.startswith(_KOHYA_TE_START):
            if name in te_profile.lora_by_kohya:
                modules.add(name)
        elif key.startswith(PEFT_DIT_PREFIX):
            module = _peft_module(key[len(PEFT_DIT_PREFIX) :], profile.lora_targets)
            if module is not None:
                modules.add(PEFT_DIT_PREFIX + module)
    return len(modules)
