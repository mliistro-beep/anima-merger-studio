"""Run the plan of a bake over the open files, one checkpoint tensor at a time.

`baked_tensors` is a generator for `core.io_write.write_safetensors`: each tensor of the output
is made when the writer asks for it and released after it is written. It opens the checkpoint and
every LoRA file once (a LoRA given twice shares one reader) and closes them when it ends.

A changed tensor is read as float32, the updates of all the LoRAs are summed into a zero tensor
with `torch.addmm_` (dW += weight * alpha / rank * up @ down), the sum is added to the stored
value and rounded once to the output type. Peak memory is a few copies of one checkpoint tensor
(stored value, sum of updates, result, decoded result for the rounding loss) plus the factors of
one module. Contributions whose weight is 0 never reach this module, so their factors are never
read. The other tensors are copied as stored bytes, or re-encoded when the output type differs.
"""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.lora_apply_plan import BakePlan, BakeStep
from anima_merger.core.lora_apply_rounding import RoundingTally, measured_loss
from anima_merger.core.lora_delta import read_factors
from anima_merger.core.lora_delta_errors import InvalidDeltaValue
from anima_merger.core.merge_snapshot import FileStamp, verify_stamps
from anima_merger.core.precision import LossTally, Precision, encode_stored, encode_tensor

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

_PRECISIONS = {precision.dtype_name: precision for precision in Precision}


@dataclass
class BakeCounts:
    """Tensors seen so far, by what happened to them: the only mutable part of a bake run."""

    changed: int = 0
    copied: int = 0
    reencoded: int = 0  # tensors written in another type than the stored one (overlaps)


@dataclass
class BakeRun:
    """Everything a bake run counts as it goes: the only mutable part of a bake run."""

    counts: BakeCounts = field(default_factory=BakeCounts)
    tally: LossTally = field(default_factory=LossTally)
    rounding: RoundingTally = field(default_factory=RoundingTally)


@dataclass(frozen=True)
class _Readers:
    checkpoint: TensorReader
    loras: dict[Path, TensorReader]


def baked_tensors(
    plan: BakePlan, run: BakeRun, stamps: Sequence[FileStamp] = ()
) -> Iterator[tuple[str, "ReadableBuffer"]]:
    """The tensors of the output in plan order, made one at a time; see the module text.

    When the last tensor has been handed over, the sources are checked against `stamps`
    (`core.merge_snapshot`) before the generator ends, so a source that changed raises
    FileChanged and nothing is published."""
    with ExitStack() as stack:
        readers = _Readers(
            stack.enter_context(open_tensors(plan.prepared.checkpoint.header)),
            {
                source.parsed.path: stack.enter_context(open_tensors(source.header))
                for source in plan.index.sources
            },
        )
        for step in plan.steps:
            yield step.out_name, _one(plan, step, readers, run)
        verify_stamps(stamps)


def _one(
    plan: BakePlan,
    step: BakeStep,
    readers: _Readers,
    run: BakeRun,
) -> "ReadableBuffer":
    """One tensor made and encoded; its float32 values are freed when this returns."""
    path = plan.prepared.checkpoint.header.path
    run.counts.reencoded += step.encoded
    if not step.changed:
        run.counts.copied += 1
        if not step.encoded:
            return readers.checkpoint.read_raw(step.source_key)
        return encode_stored(
            readers.checkpoint, path, step.info, _PRECISIONS[step.out_dtype], run.tally
        )
    run.counts.changed += 1
    precision = _PRECISIONS[step.out_dtype]
    original = readers.checkpoint.read(step.source_key)
    update = _update(plan, step, original, readers)
    encoded = encode_tensor(original + update, precision, path=path, name=step.out_name)
    run.tally.add(encoded)
    run.rounding.add(step.out_name, measured_loss(original, update, encoded.data, precision))
    return encoded.data


def _update(
    plan: BakePlan, step: BakeStep, original: torch.Tensor, readers: _Readers
) -> torch.Tensor:
    """The sum of the updates of every module that changes this tensor, as float32."""
    total = torch.zeros_like(original)
    for item in step.updates:
        source = plan.index.sources[item.source_index]
        down, up = read_factors(readers.loras[source.parsed.path], source, item.module)
        total.addmm_(up, down, alpha=item.factor)
    if not bool(torch.isfinite(total).all()):
        raise InvalidDeltaValue(
            f"the update of the tensor {step.out_name} is too large for float32 (values beyond "
            "3.4e38). Use a smaller strength, or check that the LoRA file is not damaged"
        )
    return total
