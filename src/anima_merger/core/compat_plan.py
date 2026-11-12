"""Which modules the compatibility check measures, and with which LoRAs: from headers alone.

Like the LoRA merge, a DiT module has the strength of its LoRA times the block weight of the
tensor it changes (`effective_weight`) and a text encoder module the strength alone (the block
weights belong to the DiT). A module whose weight is 0, whose weight says "copy", or whose scale
(alpha / rank) is 0 has no update and is left out for that LoRA. A module is measured once with
every LoRA that has it. No tensor data is read.
"""

from dataclasses import dataclass

from anima_merger.core.arch import LoraTarget
from anima_merger.core.compat_module import ModuleInfo
from anima_merger.core.io import short_text
from anima_merger.core.lora_delta_weight import effective_weight
from anima_merger.core.lora_format import LoraModule
from anima_merger.core.lora_merge_errors import LoraSizesDiffer
from anima_merger.core.lora_merge_prepare import PreparedMerge
from anima_merger.core.messages import message

TEXT_ENCODER_GROUP = "text_encoder"
KV_PROJECTIONS = (".k_proj", ".v_proj")


@dataclass(frozen=True)
class Item:
    """One LoRA in a module: its position, its module and weight * alpha / rank (signed)."""

    lora: int
    module: LoraModule
    factor: float


@dataclass(frozen=True)
class Task:
    """A module and the LoRAs that have an update in it."""

    info: ModuleInfo
    items: tuple[Item, ...]


def module_info(target: LoraTarget) -> ModuleInfo:
    """Where a module sits, from its target."""
    if target.part != "dit":
        return ModuleInfo(target.module, "text_encoder", None, None, TEXT_ENCODER_GROUP, False)
    kv = target.component == "cross_attn" and target.module.endswith(KV_PROJECTIONS)
    group = None if target.block is not None else target.group
    return ModuleInfo(target.module, "dit", target.block, target.component, group, kv)


def module_size(prepared: PreparedMerge, item: Item) -> tuple[int, int]:
    """(out, in) of a module as the shapes of its tensors say."""
    tensors = prepared.loras[item.lora].entry.header.tensors
    return tensors[item.module.up_key].shape[0], tensors[item.module.down_key].shape[1]


def _check_sizes(prepared: PreparedMerge, task: Task) -> None:
    first, *rest = task.items
    wanted = module_size(prepared, first)
    for item in rest:
        found = module_size(prepared, item)
        if found != wanted:
            raise LoraSizesDiffer(
                message(
                    prepared.loras[item.lora].entry.header.path,
                    f"the module {short_text(task.info.module)} is {found[0]} x {found[1]} here "
                    f"and {wanted[0]} x {wanted[1]} in "
                    f"{str(prepared.loras[first.lora].entry.header.path)!r}, so the two LoRAs "
                    "were made for models of different sizes",
                    "LoRAs made for different model sizes cannot be compared. Check only LoRAs "
                    "made for the same Anima model",
                )
            )


def build_tasks(prepared: PreparedMerge) -> tuple[Task, ...]:
    """The modules to measure, in the order they are first met.

    Raises LoraSizesDiffer when a module has other sizes in two LoRAs."""
    found: dict[str, list[Item]] = {}
    infos: dict[str, ModuleInfo] = {}
    for index, item in enumerate(prepared.loras):
        source = item.source
        for module in source.parsed.modules:
            weight = effective_weight(source.strength, source.weights, module.target)
            _add(found, infos, index, module, weight)
        for module in source.parsed.text_encoder_modules:
            _add(found, infos, index, module, source.strength)
    tasks = tuple(Task(infos[name], tuple(items)) for name, items in found.items() if items)
    for task in tasks:
        _check_sizes(prepared, task)
    return tasks


def _add(
    found: dict[str, list[Item]],
    infos: dict[str, ModuleInfo],
    lora: int,
    module: LoraModule,
    weight: float | None,
) -> None:
    name = module.target.module
    infos.setdefault(name, module_info(module.target))
    items = found.setdefault(name, [])
    if weight is None or weight == 0.0 or module.scale == 0.0:
        return
    items.append(Item(lora, module, weight * module.scale))
