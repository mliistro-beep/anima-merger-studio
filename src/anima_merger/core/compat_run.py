"""Measure every module of the compatibility check, one at a time (needs torch).

For each module the factors of the LoRAs that have an update there are read, measured
(`core.compat_measures`) and dropped; with a base checkpoint the one tensor the module changes is
read for its norm and dropped too. A tensor that cannot be read (NaN, an infinity) or numbers too
large to measure make a `ModuleProblem` for that LoRA: it has no update in that module and the
rest goes on. `cancel` is asked before each module (`Cancelled`); `progress(done, total)` counts
bytes: the stored size of the factors read and of the base tensors.

The loop over the tasks (open the files, the sizes, cancel, progress, the base tensor) is
`for_each_task`, shared with the epoch comparison (`core.compat_epochs_run`), which measures
other things from the same reads.
"""

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch

from anima_merger.core.analyze_types import shown_name
from anima_merger.core.arch import AnimaModel
from anima_merger.core.compat_base import base_key
from anima_merger.core.compat_measures import Factors, measure_module, prepare_factors
from anima_merger.core.compat_module import ModuleMeasure
from anima_merger.core.compat_plan import Item, Task
from anima_merger.core.compat_types import ModuleProblem
from anima_merger.core.escape import escape_for_record
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.io_tensor_data import TensorReader, TensorReadError, open_tensors
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn
from anima_merger.core.lora_delta import read_factors
from anima_merger.core.lora_merge_prepare import PreparedMerge

BASE_PROBLEM_INDEX = -1  # the `lora` of a ModuleProblem about the base checkpoint
_MAX_PROBLEM_CHARS = 300


@dataclass(frozen=True)
class Measured:
    modules: tuple[ModuleMeasure, ...]
    problems: tuple[ModuleProblem, ...]


def _task_bytes(
    prepared: PreparedMerge, task: Task, base: SafetensorsHeader | None, model: AnimaModel | None
) -> int:
    total = 0
    for item in task.items:
        tensors = prepared.loras[item.lora].entry.header.tensors
        total += tensors[item.module.down_key].nbytes + tensors[item.module.up_key].nbytes
    if base is not None and model is not None and task.info.part == "dit":
        total += base.tensors[base_key(model, task)].nbytes
    return total


def _read_item(
    prepared: PreparedMerge, readers: dict[Path, TensorReader], item: Item
) -> Factors | str:
    source = prepared.loras[item.lora].source
    try:
        down, up = read_factors(readers[source.parsed.path], source, item.module)
    except TensorReadError as error:
        return escape_for_record(error.problem, limit=_MAX_PROBLEM_CHARS)
    return prepare_factors(down, up, item.factor)


def _base_energy(reader: TensorReader, key: str) -> float | str:
    try:
        weight = reader.read(key)
    except TensorReadError as error:
        return escape_for_record(error.problem, limit=_MAX_PROBLEM_CHARS)
    return float(torch.linalg.vector_norm(weight, dtype=torch.float64)) ** 2


@dataclass(frozen=True)
class TaskRead:
    """One task read: the factors of the LoRAs that could be read (`parts`, by LoRA position),
    the energy of the base tensor when it was read, and the problems met, in the order met.
    `damaged` is True when a LoRA had a problem in this module."""

    task: Task
    parts: dict[int, Factors]
    base_energy: float | None
    problems: tuple[ModuleProblem, ...]
    damaged: bool


def _read_task(
    prepared: PreparedMerge,
    readers: dict[Path, TensorReader],
    base: tuple[TensorReader, AnimaModel] | None,
    task: Task,
    *,
    skip_base_if_damaged: bool,
) -> TaskRead:
    parts: dict[int, Factors] = {}
    problems: list[ModuleProblem] = []
    for item in task.items:
        found = _read_item(prepared, readers, item)
        if isinstance(found, str):
            problems.append(_problem(prepared, item.lora, task.info.module, found))
        else:
            parts[item.lora] = found
    damaged = bool(problems)
    energy = None
    if base is not None and _wants_base(task, parts) and not (damaged and skip_base_if_damaged):
        reader, model = base
        got = _base_energy(reader, base_key(model, task))
        if isinstance(got, str):
            problems.append(
                ModuleProblem(BASE_PROBLEM_INDEX, "base checkpoint", task.info.module, got)
            )
        else:
            energy = got
    return TaskRead(task, parts, energy, tuple(problems), damaged)


def for_each_task(
    prepared: PreparedMerge,
    tasks: Sequence[Task],
    base: tuple[SafetensorsHeader, AnimaModel] | None,
    handle: Callable[[TaskRead], None],
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    skip_base_if_damaged: bool = False,
) -> None:
    """Read each task and give it to `handle`, asking `cancel` before it and reporting
    `progress` after it. The base tensor of a task is not read when `skip_base_if_damaged` and a
    LoRA had a problem in it."""
    header, model = base if base is not None else (None, None)
    sizes = [_task_bytes(prepared, task, header, model) for task in tasks]
    total, done = sum(sizes), 0
    with ExitStack() as stack:
        readers = {
            item.entry.header.path: stack.enter_context(open_tensors(item.entry.header))
            for item in prepared.loras
        }
        base_reader = stack.enter_context(open_tensors(header)) if header is not None else None
        base_open = (base_reader, model) if base_reader is not None and model is not None else None
        for task, size in zip(tasks, sizes, strict=True):
            if cancel is not None and cancel():
                raise Cancelled
            read = _read_task(
                prepared, readers, base_open, task, skip_base_if_damaged=skip_base_if_damaged
            )
            handle(read)
            done += size
            if progress is not None:
                progress(done, total)


def measure_all(
    prepared: PreparedMerge,
    tasks: Sequence[Task],
    base: tuple[SafetensorsHeader, AnimaModel] | None,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> Measured:
    """The measures of every task; see the module text."""
    measured: list[ModuleMeasure] = []
    problems: list[ModuleProblem] = []

    def measure(read: TaskRead) -> None:
        problems.extend(read.problems)
        measured.append(measure_module(read.task.info, read.parts, read.base_energy))

    for_each_task(prepared, tasks, base, measure, progress=progress, cancel=cancel)
    return Measured(tuple(measured), tuple(problems))


def _wants_base(task: Task, parts: dict[int, Factors]) -> bool:
    return task.info.part == "dit" and any(f.energy > 0.0 for f in parts.values())


def _problem(prepared: PreparedMerge, lora: int, module: str, text: str) -> ModuleProblem:
    name = shown_name(prepared.loras[lora].entry.header.path.name)
    return ModuleProblem(lora, name, module, text)
