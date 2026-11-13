"""Measure every module of the epoch comparison, one at a time, for all the epochs (needs torch).

Like the compatibility check (`core.compat_run`) but built for many LoRAs: for each module the
factors of all the epochs are read, and only what the comparison needs is computed from the r x r
matrices (`core.compat_measures`): the energy of each epoch, the inner product of each epoch
with the previous one and with the final one. No overlaps and no pairs: the cost grows with the
number of epochs, not with their square. With a base checkpoint the one tensor a module changes
is read ONCE and its energy is shared by all the epochs.

A tensor that cannot be read (NaN, an infinity) or numbers too large to measure make a
`ModuleProblem` for that epoch and the whole module is left out for every epoch (a module in some
epochs only would look like movement; its base tensor is not read either). `cancel` is asked
before each module (`Cancelled`); `progress(done, total)` counts bytes, as in the check. The loop
over the modules is the one of the check (`core.compat_run.for_each_task`).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from anima_merger.core.arch import AnimaModel
from anima_merger.core.compat_measures import Factors, inner_product
from anima_merger.core.compat_module import ModuleInfo
from anima_merger.core.compat_plan import Task
from anima_merger.core.compat_run import TaskRead, for_each_task
from anima_merger.core.compat_types import ModuleProblem
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_merge_prepare import PreparedMerge


@dataclass(frozen=True)
class EpochModule:
    """One module over the epochs (tuples are in epoch order; an epoch with no update there has
    energy 0). `dot_previous[k]` is <dW_k, dW_(k-1)> (0 for the first epoch) and `dot_final[k]`
    is <dW_k, dW_final>."""

    info: ModuleInfo
    energies: tuple[float, ...]
    dot_previous: tuple[float, ...]
    dot_final: tuple[float, ...]
    base_energy: float | None


@dataclass(frozen=True)
class EpochsMeasured:
    """The modules measured (those with no problem in any epoch) and every problem met."""

    modules: tuple[EpochModule, ...]
    problems: tuple[ModuleProblem, ...]


def measure_epoch_module(
    info: ModuleInfo, parts: dict[int, Factors], count: int, base_energy: float | None
) -> EpochModule:
    """The energies and inner products of the epochs that have an update in the module."""
    active = {index: f for index, f in parts.items() if f.energy > 0.0}
    final = active.get(count - 1)
    energies = tuple(active[k].energy if k in active else 0.0 for k in range(count))
    previous = tuple(
        inner_product(active[k], active[k - 1]) if k in active and k - 1 in active else 0.0
        for k in range(count)
    )
    to_final = tuple(
        inner_product(active[k], final) if final is not None and k in active else 0.0
        for k in range(count)
    )
    return EpochModule(info, energies, previous, to_final, base_energy)


def measure_epochs(
    prepared: PreparedMerge,
    tasks: Sequence[Task],
    base: tuple[SafetensorsHeader, AnimaModel] | None,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> EpochsMeasured:
    """The measures of every task; see the module text."""
    count = len(prepared.loras)
    measured: list[EpochModule] = []
    problems: list[ModuleProblem] = []

    def measure(read: TaskRead) -> None:
        problems.extend(read.problems)
        if not read.damaged:
            module = measure_epoch_module(read.task.info, read.parts, count, read.base_energy)
            measured.append(module)

    for_each_task(
        prepared, tasks, base, measure, progress=progress, cancel=cancel, skip_base_if_damaged=True
    )
    return EpochsMeasured(tuple(measured), tuple(problems))
