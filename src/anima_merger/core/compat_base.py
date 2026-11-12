"""The base checkpoint of a compatibility check: is it the one the LoRAs fit, and its tensors.

The check compares the sum of the updates with the weights it changes, so the checkpoint must be
of the generation the LoRAs end up in and every tensor a LoRA module changes must have the shape
of that module (`BaseCheckpointMismatch` otherwise, before anything is measured). Only the
tensors the measured modules change are read, one at a time. The text encoder is not part of
the checkpoint, so its modules have no base.
"""

from collections.abc import Sequence

from anima_merger.core.arch import AnimaModel, ArchitectureError, detect_anima
from anima_merger.core.compat_errors import BaseCheckpointMismatch
from anima_merger.core.compat_plan import Task, module_size
from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.lora_merge_prepare import PreparedMerge
from anima_merger.core.messages import message


def check_base(
    header: SafetensorsHeader, prepared: PreparedMerge, tasks: Sequence[Task]
) -> AnimaModel:
    """The recognized base checkpoint; raises BaseCheckpointMismatch with what to do."""
    try:
        model = detect_anima(header)
    except ArchitectureError as error:
        raise BaseCheckpointMismatch(
            message(
                header.path,
                f"it is not a checkpoint this version can use as a base ({short_text(str(error))})",
                "Give an Anima checkpoint of the same generation as the LoRAs, or leave the "
                "base out",
            )
        ) from error
    wanted = prepared.target_blocks
    if model.block_count != wanted:
        raise BaseCheckpointMismatch(
            message(
                header.path,
                f"the checkpoint has {model.block_count} blocks but the LoRAs end up in a model "
                f"of {wanted} blocks (the largest generation among them)",
                f"Give a checkpoint of {wanted} blocks as the base, or leave the base out",
            )
        )
    for task in tasks:
        if task.info.part == "dit":
            _check_shape(header, model, prepared, task)
    return model


def base_key(model: AnimaModel, task: Task) -> str:
    """The key in the checkpoint file of the tensor the module changes."""
    return model.file_key(task.items[0].module.target.weight_key)


def _check_shape(
    header: SafetensorsHeader, model: AnimaModel, prepared: PreparedMerge, task: Task
) -> None:
    key = base_key(model, task)
    found = header.tensors.get(key)
    for item in task.items:
        shape = module_size(prepared, item)
        if found is None or found.shape != shape:
            what = "has no such tensor" if found is None else f"has shape {found.shape}"
            raise BaseCheckpointMismatch(
                message(
                    header.path,
                    f"the module {task.info.module!r} of "
                    f"{str(prepared.loras[item.lora].entry.header.path)!r} changes a matrix of "
                    f"{shape[0]} x {shape[1]} and the checkpoint {what} for {key!r}",
                    "Give the checkpoint the LoRAs were trained on (same model size), or leave "
                    "the base out",
                )
            )
