"""Run the plan of a LoRA merge over the open files, one output module at a time.

`merged_tensors` is a generator for `core.io_write.write_safetensors`: for each module of the
plan it reads the factors of the contributions that count (a contribution with weight 0 never
reaches the plan, so its factors are never read), makes the merged factors in float32 and hands
over their encoded bytes (the alpha first in the kohya format, then the down matrix, then the up
matrix) before it goes to the next module. Peak memory is the factors of one module of every LoRA
plus the merged ones. It opens every LoRA file once (a LoRA given twice shares one reader) and
closes them when it ends; when the last tensor has been handed over the sources are checked
against their stamps (`core.merge_snapshot`), so a source that changed raises FileChanged and
nothing is published.

`measure_energy` is the first pass of the svd mode: the same factors are read and the energy the
rank keeps is measured per module, without building the merged factors of a module that loses
nothing. It is needed before the writing because the recipe, which goes into the header, states
the energy kept. With a dynamic rank rule the pass also decides the rank of every module (the
`rank` of its `ModuleEnergy`): the plan is then rebuilt with those ranks (`MergePlan.with_ranks`)
before the header is made. The writing builds every module at the planned rank, so the file
matches its header by construction.
"""

import struct
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.jobs import CancelFn, Cancelled
from anima_merger.core.lora_delta import read_factors
from anima_merger.core.lora_merge_factors import (
    Part,
    concat_factors,
    ruled_energy,
    svd_factors,
    update_energy,
)
from anima_merger.core.lora_merge_plan import MergePlan, ModulePlan
from anima_merger.core.lora_merge_request import MergeMode
from anima_merger.core.merge_snapshot import FileStamp, verify_stamps
from anima_merger.core.precision import LossTally, encode_tensor

if TYPE_CHECKING:
    import torch
    from _typeshed import ReadableBuffer


__all__ = ["MergeRun", "ModuleEnergy", "factor_bytes", "measure_energy", "merged_tensors"]

# A module whose summed update has less energy than this share of the energies of its parts
# cancels out: what it "loses" is rounding noise, so it counts as fully kept.
NEGLIGIBLE_ENERGY = 1e-12


@dataclass
class MergeRun:
    """Everything a merge run counts as it goes: the only mutable part of a merge run."""

    modules: int = 0
    tally: LossTally = field(default_factory=LossTally)


@dataclass(frozen=True)
class ModuleEnergy:
    """The energy (squared norm) of the sum of the updates of a module, and what the rank keeps."""

    module: str
    rank: int
    kept: float
    total: float

    @property
    def share(self) -> float:
        """The part of the energy kept, 0 to 1; a sum that cancels out has nothing to lose."""
        return self.kept / self.total if self.total > 0.0 else 1.0


def _open(plan: MergePlan, stack: ExitStack) -> dict[Path, TensorReader]:
    return {
        path: stack.enter_context(open_tensors(header))
        for path, header in {
            item.entry.header.path: item.entry.header for item in plan.prepared.loras
        }.items()
    }


def _parts(plan: MergePlan, module: ModulePlan, readers: dict[Path, TensorReader]) -> list[Part]:
    """The (down, up, factor) of every contribution of a module, read from the files."""
    parts: list[Part] = []
    for item in module.contributions:
        source = plan.prepared.loras[item.source_index].source
        down, up = read_factors(readers[source.parsed.path], source, item.module)
        parts.append((down, up, item.factor))
    return parts


def _module_bytes(plan: MergePlan, module: ModulePlan) -> int:
    """The stored size of the factors of every contribution of a module."""
    total = 0
    for item in module.contributions:
        tensors = plan.prepared.loras[item.source_index].entry.header.tensors
        total += tensors[item.module.down_key].nbytes + tensors[item.module.up_key].nbytes
    return total


def factor_bytes(plan: MergePlan) -> int:
    """The bytes of factors one pass over the plan reads (the stored size of the tensors)."""
    return sum(_module_bytes(plan, module) for module in plan.modules)


def merged_tensors(
    plan: MergePlan, run: MergeRun, dest: Path, stamps: Sequence[FileStamp] = ()
) -> Iterator[tuple[str, "ReadableBuffer"]]:
    """The tensors of the output in plan order, made one module at a time; see the module text.

    `dest` only names the output in the messages of the encoder."""
    with ExitStack() as stack:
        readers = _open(plan, stack)
        for module in plan.modules:
            down, up = _merged(plan, _parts(plan, module, readers), module)
            keys = plan.key_names(module)
            if keys.alpha is not None:
                yield keys.alpha, struct.pack("<f", float(module.rank))
            yield keys.down, _encode(plan, down, dest, keys.down, run)
            yield keys.up, _encode(plan, up, dest, keys.up, run)
            run.modules += 1
        verify_stamps(stamps)


def _merged(
    plan: MergePlan, parts: list[Part], module: ModulePlan
) -> tuple["torch.Tensor", "torch.Tensor"]:
    if plan.mode is MergeMode.CONCAT:
        return concat_factors(parts)
    result = svd_factors(parts, module.rank)  # the rank planned: the file matches its header
    return result.down, result.up


def _encode(
    plan: MergePlan, values: "torch.Tensor", dest: Path, name: str, run: MergeRun
) -> "ReadableBuffer":
    encoded = encode_tensor(values, plan.precision, path=dest, name=name)
    run.tally.add(encoded)
    return encoded.data


def measure_energy(
    plan: MergePlan,
    *,
    on_bytes: Callable[[int], None] | None = None,
    cancel: CancelFn | None = None,
) -> tuple[ModuleEnergy, ...]:
    """The energy kept by the rank of every module (svd mode); `on_bytes` gets the bytes of
    factors read so far, `cancel` is asked before each module (Cancelled when it says so)."""
    energies: list[ModuleEnergy] = []
    read = 0
    with ExitStack() as stack:
        readers = _open(plan, stack)
        for module in plan.modules:
            if cancel is not None and cancel():
                raise Cancelled
            rank, kept, total, reference = _module_energy(plan, module, readers)
            if total <= NEGLIGIBLE_ENERGY * reference:
                kept = total
            energies.append(ModuleEnergy(module.target.module, rank, kept, total))
            if on_bytes is not None:
                read += _module_bytes(plan, module)
                on_bytes(read)
    return tuple(energies)


def _module_energy(
    plan: MergePlan, module: ModulePlan, readers: dict[Path, TensorReader]
) -> tuple[int, float, float, float]:
    """(rank, kept, total, reference) of a module: the rank is the one the rule picks, or the
    planned one."""
    parts = _parts(plan, module, readers)
    if plan.rule is not None and plan.rule.is_dynamic:
        found = ruled_energy(parts, plan.rule, module.lossless_rank)
        return found.rank, found.kept, found.total, found.reference
    kept, total, reference = update_energy(parts, module.rank, truncated=module.truncated)
    return module.rank, kept, total, reference
