"""The tensor keys a LoRA module has in each file format, from its target alone.

kohya: `lora_unet_<name>.lora_down.weight`, `.lora_up.weight` and `.alpha` (`lora_te_<name>` for
the text encoder part). PEFT: `diffusion_model.<module path>.lora_A.weight` and `.lora_B.weight`,
DiT only, with no alpha tensor (the scale is 1). The suffixes come from the tables of `keys.py`,
the names of the module from `core/arch/lora_names.py`. Used by the format conversion and by the
LoRA merge, which both write files in these two formats. Pure, no torch.
"""

from dataclasses import dataclass

from anima_merger.core.arch import PEFT_DIT_PREFIX, LoraTarget
from anima_merger.core.lora_format.keys import KOHYA_SUFFIXES, PEFT_SUFFIXES

_KOHYA_BY_ROLE = {role: suffix for suffix, role in KOHYA_SUFFIXES.items()}
_PEFT_BY_ROLE = {role: suffix for suffix, role in PEFT_SUFFIXES.items()}


@dataclass(frozen=True)
class ModuleKeyNames:
    """The keys of one module in a file; `alpha` is None where the format has no alpha tensor."""

    down: str
    up: str
    alpha: str | None


def kohya_key_names(target: LoraTarget) -> ModuleKeyNames:
    """The kohya keys of a module (DiT or text encoder), with its alpha tensor."""
    base = target.kohya_name
    return ModuleKeyNames(
        f"{base}.{_KOHYA_BY_ROLE['down']}",
        f"{base}.{_KOHYA_BY_ROLE['up']}",
        f"{base}.{_KOHYA_BY_ROLE['alpha']}",
    )


def peft_key_names(target: LoraTarget) -> ModuleKeyNames:
    """The PEFT keys of a DiT module; the format has no alpha tensor."""
    base = f"{PEFT_DIT_PREFIX}{target.module}"
    return ModuleKeyNames(f"{base}{_PEFT_BY_ROLE['down']}", f"{base}{_PEFT_BY_ROLE['up']}", None)
