"""The modules a LoRA can target, and the names LoRA files give them.

A LoRA module is a linear layer of the model: its canonical key is `<module>.weight`. The kohya
name of a module is `lora_unet_` (DiT) or `lora_te_` (text encoder) plus the module path with its
dots turned into underscores (sd-scripts, networks/lora_anima.py); for the text encoder the path
is taken without the leading `model.` of the file keys (`lora_te_layers_0_mlp_down_proj` is
`model.layers.0.mlp.down_proj`). That cannot be parsed back reliably, because component names
hold underscores themselves (`cross_attn`), so a lookup goes through the table built here from
the canonical keys. PEFT names are the module path itself. Handling of file prefixes
(`diffusion_model.`...) and parsing LoRA files is not part of this module.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from anima_merger.core.arch.layout import Component, TensorSpec

LoraPart = Literal["dit", "text_encoder"]

KOHYA_UNET_PREFIX = "lora_unet"
KOHYA_TE_PREFIX = "lora_te"
# Key prefix of the PEFT format: `diffusion_model.<module path>.lora_A.weight`, DiT only.
PEFT_DIT_PREFIX = "diffusion_model."
_KOHYA_PREFIXES: Mapping[LoraPart, str] = MappingProxyType(
    {"dit": KOHYA_UNET_PREFIX, "text_encoder": KOHYA_TE_PREFIX}
)
_WEIGHT_SUFFIX = ".weight"


def kohya_module_name(module: str, part: LoraPart = "dit", *, omit: str = "") -> str:
    """The kohya LoRA name of a module path.

    `blocks.0.cross_attn.k_proj` gives `lora_unet_blocks_0_cross_attn_k_proj`.

    `omit` is a leading part of the path that the name leaves out (`model.` for the text encoder).
    """
    return f"{_KOHYA_PREFIXES[part]}.{module.removeprefix(omit)}".replace(".", "_")


@dataclass(frozen=True)
class LoraTarget:
    """A linear layer a LoRA can target."""

    module: str  # canonical module path, without ".weight"
    weight_key: str  # canonical key of its weight
    kohya_name: str
    group: str
    block: int | None  # index of the main block; None outside the main blocks
    component: Component | None  # main blocks only
    # True for the main-block linears of the DiT: every one was seen in real LoRAs. The
    # llm_adapter, x_embedder, t_embedder and final_layer linears can be trained by sd-scripts
    # through include_patterns, but they are off by default and no loader was tested with them.
    # Always False for the text encoder: its 196 linears were seen in a real LoRA, but whether a
    # loader (ComfyUI) applies them for Anima was not tested, so they are kept apart by `part`.
    verified: bool
    # The model the module belongs to. For the text encoder `block` and `component` are None and
    # the group is "text_encoder": the block weights of the app are the DiT's, not its layers'.
    part: LoraPart = "dit"


def build_lora_targets(
    tensors: Mapping[str, TensorSpec], *, part: LoraPart = "dit", omit: str = ""
) -> tuple[Mapping[str, LoraTarget], Mapping[str, LoraTarget]]:
    """Targets by module path (layout order) and by kohya name, from a canonical-key mapping.

    `part` picks the kohya prefix and `omit` the leading part of the path left out of the names.

    Biases, norms, embeddings, buffers and opaque groups are not targets. Two modules with the
    same kohya name would make LoRA files ambiguous: that is a layout bug, so ValueError.
    """
    by_module: dict[str, LoraTarget] = {}
    by_kohya: dict[str, LoraTarget] = {}
    for key, spec in tensors.items():
        if spec.kind != "linear" or not key.endswith(_WEIGHT_SUFFIX):
            continue
        module = key.removesuffix(_WEIGHT_SUFFIX)
        target = LoraTarget(
            module=module,
            weight_key=key,
            kohya_name=kohya_module_name(module, part, omit=omit),
            group=spec.group,
            block=spec.block,
            component=spec.component,
            verified=part == "dit" and spec.component is not None,
            part=part,
        )
        if target.kohya_name in by_kohya:
            other = by_kohya[target.kohya_name].module
            raise ValueError(
                f"layout bug: modules {other!r} and {module!r} have the same LoRA name "
                f"{target.kohya_name!r}"
            )
        by_module[module] = target
        by_kohya[target.kohya_name] = target
    return MappingProxyType(by_module), MappingProxyType(by_kohya)
