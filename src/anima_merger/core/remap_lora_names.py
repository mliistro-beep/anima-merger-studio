"""The names a LoRA gets when its blocks move to a larger generation.

Only the block number of a module changes. The new name is built from the profile of the target
generation (the kohya name or the module path of the `LoraTarget` that sits where the block
lands), never by editing the text of the old name; the rest of each key (`.lora_down.weight`,
`.alpha`...) is carried over unchanged. Modules outside the main blocks (llm_adapter, embedders,
final layer) and the whole text encoder part keep their names. Pure, no torch.

`block_retargeter` and `retarget_lora` hold the one rule of where a module lands, for the file
remap (`lora_key_names`) and for the remap in memory (`LoraSource.remapped`).
"""

from collections.abc import Callable, Mapping
from dataclasses import replace

from anima_merger.core.arch import PEFT_DIT_PREFIX, ArchProfile, BlockManifest, LoraTarget
from anima_merger.core.lora_format.model import LoraFileFormat, LoraModule, ParsedLora
from anima_merger.core.remap_keys import block_key_pairs


def block_retargeter(
    manifest: BlockManifest, target_profile: ArchProfile
) -> Callable[[LoraTarget], LoraTarget]:
    """The function that gives the target a main-block module has in the larger generation.

    A module outside the main blocks keeps its target. The blocks inserted by the manifest get
    no module: they stay as the checkpoint has them.
    """
    moved = {p.source: p.dest for p in block_key_pairs(manifest) if not p.inserted}
    by_weight = {t.weight_key: t for t in target_profile.lora_targets.values()}

    def retarget(target: LoraTarget) -> LoraTarget:
        return target if target.block is None else by_weight[moved[target.weight_key]]

    return retarget


def retarget_lora(
    parsed: ParsedLora, manifest: BlockManifest, target_profile: ArchProfile
) -> ParsedLora:
    """The same LoRA with the DiT modules read against the larger generation (in memory).

    Keys, ranks and alphas are those of the file; only the target of each main-block module
    changes. The text encoder part and the sizes are untouched.
    """
    retarget = block_retargeter(manifest, target_profile)
    modules = tuple(replace(m, target=retarget(m.target)) for m in parsed.modules)
    return replace(parsed, modules=modules)


def lora_key_names(
    parsed: ParsedLora, manifest: BlockManifest, target_profile: ArchProfile
) -> dict[str, str]:
    """Source key -> key in the remapped file, for every tensor of the LoRA."""
    retarget = block_retargeter(manifest, target_profile)
    names: dict[str, str] = {}
    for module in parsed.modules:
        target = module.target
        new = retarget(target)
        names.update(_module_names(module, _base(target, parsed.file_format), new, parsed))
    for module in parsed.text_encoder_modules:
        names.update(_module_names(module, _base(module.target, "kohya"), module.target, parsed))
    return names


def _base(target: LoraTarget, file_format: LoraFileFormat) -> str:
    """The part of a key of this module that the module name accounts for."""
    return target.kohya_name if file_format == "kohya" else f"{PEFT_DIT_PREFIX}{target.module}"


def _module_names(
    module: LoraModule, old_base: str, new: LoraTarget, parsed: ParsedLora
) -> Mapping[str, str]:
    new_base = _base(new, parsed.file_format) if new.part == "dit" else old_base
    keys = (module.down_key, module.up_key, module.alpha_key)
    # The parser matched each key by exactly this base, so the rest of the key is its suffix.
    return {key: new_base + key[len(old_base) :] for key in keys if key is not None}


def highest_block(parsed: ParsedLora, manifest: BlockManifest) -> int | None:
    """The highest main block the remapped LoRA touches; None if it touches no main block."""
    return max(
        (
            manifest.new_position(m.target.block)
            for m in parsed.modules
            if m.target.block is not None
        ),
        default=None,
    )
