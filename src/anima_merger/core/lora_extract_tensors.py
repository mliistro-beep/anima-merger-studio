"""Run the plan of a LoRA extraction over the two open checkpoints, one module at a time.

`measure_modules` is the first pass: for each module of the plan the weight is read from A and
from B (float32); when they are the same the module is `identical`. With a dynamic rule
(`sv_ratio`, `sv_fro`) the difference `D = B - A` is also decomposed (`core.lora_extract_factors`)
and the rule gives the rank, with the energy it keeps: the header of the file has to be made from
that (which modules exist, their ranks, the energy the recipe states). With a fixed rank nothing is
decomposed: the pass only finds the identical modules (the rank is known), the energy is measured
while the file is written and the recipe states none. Nothing is kept from the pass but numbers.

`extracted_tensors` is the generator for `core.io_write.write_safetensors`: for each module of
the plan it reads the same two weights, decomposes the difference (with a dynamic rule this is
the second time; the decomposition is deterministic on one machine, best effort across machines,
and the kept energy of every module is compared with the first pass: a difference above
`DRIFT_TOLERANCE` raises RankChangedBetweenPasses and nothing is published), builds the factors
at the planned rank and hands over their encoded bytes (the alpha first in the kohya format,
then the down matrix, then the up matrix) before it goes to the next module. The numbers of the
modules written are collected in `ExtractRun.measures`. Peak memory is the two weights of one
module, their difference and the factors. When the last tensor has been handed over the sources
are checked against their stamps (`core.merge_snapshot`), so a source that changed raises
FileChanged and nothing is published.
"""

import struct
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.jobs import CancelFn, Cancelled
from anima_merger.core.lora_delta_errors import FLOAT32_ADVICE, InvalidDeltaValue
from anima_merger.core.lora_extract_errors import RankChangedBetweenPasses
from anima_merger.core.lora_extract_factors import (
    Decomposition,
    decompose,
    make_factors,
    pick_rank,
)
from anima_merger.core.lora_extract_plan import ExtractPlan, ModuleMeasure, ModulePlan
from anima_merger.core.merge_snapshot import FileStamp, verify_stamps
from anima_merger.core.precision import LossTally, encode_tensor

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

__all__ = ["DRIFT_TOLERANCE", "ExtractRun", "extracted_tensors", "measure_modules"]

DRIFT_TOLERANCE = 1e-4  # relative: the kept energy of a module in the second pass against the first


@dataclass
class ExtractRun:
    """Everything an extraction run counts as it goes: the only mutable part of a run."""

    modules: int = 0
    tally: LossTally = field(default_factory=LossTally)
    measures: list[ModuleMeasure] = field(default_factory=list)


def _open(plan: ExtractPlan, stack: ExitStack) -> tuple[TensorReader, TensorReader]:
    base = stack.enter_context(open_tensors(plan.prepared.base.header))
    tuned = stack.enter_context(open_tensors(plan.prepared.tuned.header))
    return base, tuned


def _difference(base: torch.Tensor, tuned: torch.Tensor, module: ModulePlan) -> torch.Tensor:
    delta = tuned - base
    if not bool(torch.isfinite(delta).all()):
        raise InvalidDeltaValue(
            f"the difference of the weight {module.target.module!r} between the two checkpoints "
            f"is too large for float32. {FLOAT32_ADVICE}"
        )
    return delta


def _module_bytes(plan: ExtractPlan, module: ModulePlan) -> int:
    base = plan.prepared.base.header.tensors[module.base_key]
    return base.nbytes + plan.prepared.tuned.header.tensors[module.tuned_key].nbytes


def measure_modules(
    plan: ExtractPlan,
    *,
    on_bytes: Callable[[int], None] | None = None,
    cancel: CancelFn | None = None,
) -> tuple[ModuleMeasure, ...]:
    """The first pass: one `ModuleMeasure` per module of the plan, in order.

    `on_bytes` gets the bytes of weights read so far (both checkpoints), `cancel` is asked
    before each module (Cancelled when it says so). Raises the errors of the reader and
    InvalidDeltaValue for a difference that does not fit float32.
    """
    measures: list[ModuleMeasure] = []
    read = 0
    with ExitStack() as stack:
        base, tuned = _open(plan, stack)
        for module in plan.modules:
            if cancel is not None and cancel():
                raise Cancelled
            measures.append(_measure(plan, module, base, tuned))
            read += _module_bytes(plan, module)
            if on_bytes is not None:
                on_bytes(read)
    return tuple(measures)


def _measure(
    plan: ExtractPlan, module: ModulePlan, base: TensorReader, tuned: TensorReader
) -> ModuleMeasure:
    name = module.target.module
    weight_a, weight_b = base.read(module.base_key), tuned.read(module.tuned_key)
    if torch.equal(weight_a, weight_b):
        return ModuleMeasure(name, True, 0, 0.0, 0.0, 0.0)
    if not plan.rule.is_dynamic:  # the rank is the cap and no value is looked at
        return ModuleMeasure(name, False, module.cap, 0.0, 0.0, 0.0)
    return _decomposed(plan, module, weight_a, weight_b)


def _decomposed(
    plan: ExtractPlan, module: ModulePlan, weight_a: torch.Tensor, weight_b: torch.Tensor
) -> ModuleMeasure:
    delta = _difference(weight_a, weight_b, module)
    energy_a = _energy(weight_a)
    del weight_a, weight_b  # only the difference is needed from here
    found = decompose(delta, module.cap)
    rank = pick_rank(plan.rule, found, module.cap)
    return ModuleMeasure(module.target.module, False, rank, found.kept(rank), found.total, energy_a)


def _energy(values: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(values.reshape(-1), dtype=torch.float64) ** 2)


def _check_same(measure: ModuleMeasure, first: ModuleMeasure) -> None:
    allowed = DRIFT_TOLERANCE * max(first.kept, first.total * 1e-12)
    if abs(measure.kept - first.kept) > allowed:
        raise RankChangedBetweenPasses(
            f"the result for the module {measure.module!r} changed between the two passes of the "
            f"extraction (energy kept {measure.kept:.6g} against {first.kept:.6g} in the first). "
            "The checkpoints may have changed while they were read, or the decomposition is not "
            "deterministic on this machine. Nothing was published. Run the extraction again, and "
            "report it if it repeats"
        )


def extracted_tensors(
    plan: ExtractPlan,
    run: ExtractRun,
    dest: Path,
    stamps: Sequence[FileStamp] = (),
    expected: Sequence[ModuleMeasure] | None = None,
) -> Iterator[tuple[str, "ReadableBuffer"]]:
    """The tensors of the output in plan order, made one module at a time; see the module text.

    `dest` only names the output in the messages of the encoder; `expected` are the measures of
    the first pass of a dynamic rule, one per module of the plan, which the numbers of this
    pass must match."""
    with ExitStack() as stack:
        base, tuned = _open(plan, stack)
        for index, module in enumerate(plan.modules):
            measure, found = _written(plan, module, base, tuned)
            if expected is not None:
                _check_same(measure, expected[index])
            run.measures.append(measure)
            down, up = make_factors(found, module.rank)  # the rank planned: the file matches
            keys = plan.key_names(module)
            if keys.alpha is not None:
                yield keys.alpha, struct.pack("<f", float(module.rank))
            yield keys.down, _encode(plan, down, dest, keys.down, run)
            yield keys.up, _encode(plan, up, dest, keys.up, run)
            run.modules += 1
        verify_stamps(stamps)


def _written(
    plan: ExtractPlan, module: ModulePlan, base: TensorReader, tuned: TensorReader
) -> tuple[ModuleMeasure, Decomposition]:
    weight_a, weight_b = base.read(module.base_key), tuned.read(module.tuned_key)
    delta = _difference(weight_a, weight_b, module)
    energy_a = _energy(weight_a)
    del weight_a, weight_b
    found = decompose(delta, module.cap)
    measure = ModuleMeasure(
        module.target.module, False, module.rank, found.kept(module.rank), found.total, energy_a
    )
    return measure, found


def _encode(
    plan: ExtractPlan, values: torch.Tensor, dest: Path, name: str, run: ExtractRun
) -> "ReadableBuffer":
    encoded = encode_tensor(values, plan.precision, path=dest, name=name)
    run.tally.add(encoded)
    return encoded.data
