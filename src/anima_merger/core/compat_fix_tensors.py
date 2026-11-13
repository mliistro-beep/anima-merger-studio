"""Run the plan of a conflict fix over the open files, one module at a time (needs torch).

`fixed_tensors` is a generator for `core.io_write.write_safetensors`: for each module of the LoRA
to fix, in plan order, it reads the factors of both LoRAs (`core.compat_fix_load`), corrects the
matrices of the side asked for when the plan says so (`core.compat_fix_correct`), hands over the
encoded bytes (the alpha first, copied byte for byte, then `down`, then `up`) and measures the
pair before and after (`core.compat_fix_measure`). Then it reads the modules only the reference
has, for their share of the measures. The same generator, drained and not written, is the dry run.

Peak memory is the factors of one module of each LoRA and the corrected matrix. `cancel` is asked
before each module (`Cancelled`); when the last module is done the sources are checked against
their stamps (`core.merge_snapshot`), so a source that changed raises FileChanged and nothing is
published.

A problem in a module of a file is a result, not an error: factors with NaN or infinity, or numbers
too large to measure, in either LoRA make the module of the LoRA to fix a copy (converted if the
output precision is different), listed in `FixRun.problems`; a copy of a module with NaN or
infinity keeps those values as they are (the module is also in `FixRun.damaged`, so the report
says the written file holds them), but a finite value that does not fit the output precision is
the error `FixResultDamaged`, copied or not. A result the fix itself would make damaged (NaN,
infinity, or numbers that do not fit the output precision) is the same error: nothing is
published. A read that fails for another reason than non-finite values (no memory, a tensor over
the size limit, a wrong dtype) is not a problem of the module: its typed error stops the job, and
so does a failure of the computer (`core.compat_fix_guard`).
"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from anima_merger.core.analyze_types import shown_name
from anima_merger.core.compat_fix_correct import corrected_module
from anima_merger.core.compat_fix_errors import FixResultDamaged
from anima_merger.core.compat_fix_guard import computing
from anima_merger.core.compat_fix_load import Damaged, Read, load_module
from anima_merger.core.compat_fix_measure import Written, measure_reference_only, record_module
from anima_merger.core.compat_fix_plan import (
    FIXED,
    REFERENCE,
    FixModule,
    FixPlan,
    ReferenceOnly,
    Treatment,
)
from anima_merger.core.compat_fix_request import CompatFixRequest
from anima_merger.core.compat_fix_state import FixRun, ModuleOutcome
from anima_merger.core.compat_types import ModuleProblem
from anima_merger.core.io import short_text
from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.jobs import CancelFn, Cancelled
from anima_merger.core.lora_delta_source import LoraSource
from anima_merger.core.lora_format import LoraModule
from anima_merger.core.merge_snapshot import FileStamp, verify_stamps
from anima_merger.core.messages import message
from anima_merger.core.precision import PrecisionError, PrecisionOverflow, encode_tensor

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

__all__ = ["fixed_tensors"]


@dataclass(frozen=True, eq=False)
class _Context:
    plan: FixPlan
    request: CompatFixRequest
    dest: Path
    readers: tuple[TensorReader, TensorReader]  # indexed by REFERENCE and FIXED
    run: FixRun

    def source(self, lora: int) -> LoraSource:
        return self.plan.prepared.loras[lora].source

    def load(self, lora: int, module: LoraModule, factor: float) -> Read:
        return load_module(self.readers[lora], self.source(lora), module, factor)


def fixed_tensors(
    plan: FixPlan,
    request: CompatFixRequest,
    run: FixRun,
    dest: Path,
    stamps: Sequence[FileStamp],
    *,
    on_bytes: Callable[[int], None],
    cancel: CancelFn | None = None,
) -> Iterator[tuple[str, "ReadableBuffer"]]:
    """The tensors of the output in plan order; see the module text. `dest` only names the output
    in the messages of the encoder; `on_bytes` gets the bytes of factors read so far."""
    done = 0
    with ExitStack() as stack:
        headers = [item.entry.header for item in plan.prepared.loras]
        readers = (
            stack.enter_context(open_tensors(headers[REFERENCE])),
            stack.enter_context(open_tensors(headers[FIXED])),
        )
        context = _Context(plan, request, dest, readers, run)
        for module in plan.modules:
            _ask(cancel)
            down, up = _process(context, module)
            if module.module.alpha_key is not None:
                yield module.module.alpha_key, readers[FIXED].read_raw(module.module.alpha_key)
            yield module.module.down_key, down
            yield module.module.up_key, up
            done += module.read_bytes
            on_bytes(done)
        for only in plan.reference_only:
            _ask(cancel)
            _measure_only_reference(context, only)
            done += only.read_bytes
            on_bytes(done)
        verify_stamps(stamps)


def _ask(cancel: CancelFn | None) -> None:
    if cancel is not None and cancel():
        raise Cancelled


def _problem(context: _Context, lora: int, module: str, text: str) -> ModuleProblem:
    return ModuleProblem(lora, shown_name(context.plan.paths[lora].name), module, text)


def _measure_only_reference(context: _Context, only: ReferenceOnly) -> None:
    with computing(context.plan.paths[REFERENCE], only.info.module):
        loaded = context.load(REFERENCE, only.item.module, only.item.factor)
        if loaded.problem is not None:
            context.run.problems.append(
                _problem(context, REFERENCE, only.info.module, loaded.problem)
            )
        measure_reference_only(context.run, only.info, loaded)


def _process(context: _Context, module: FixModule) -> tuple["ReadableBuffer", "ReadableBuffer"]:
    """Read, correct, encode and measure one module of the LoRA to fix; its (down, up) bytes.
    A failure of the computer anywhere in this work is one typed error (`computing`)."""
    with computing(context.plan.paths[FIXED], module.info.module):
        return _work(context, module)


def _work(context: _Context, module: FixModule) -> tuple["ReadableBuffer", "ReadableBuffer"]:
    run = context.run
    fix = context.load(FIXED, module.module, module.fixed.factor if module.fixed else 0.0)
    ref = None
    if module.reference is not None:
        ref = context.load(REFERENCE, module.reference.module, module.reference.factor)
    for lora, read in ((REFERENCE, ref), (FIXED, fix)):
        if read is not None and read.problem is not None:
            run.problems.append(_problem(context, lora, module.info.module, read.problem))
    if isinstance(fix, Damaged):
        run.damaged.append(module.info.module)
        run.outcomes.append(ModuleOutcome(module.info, Treatment.PROBLEM))
        record_module(run, module, fix, ref, None)
        return _stored_bytes(context, module)
    result = corrected_module(context.request, module, fix, ref)
    run.outcomes.append(ModuleOutcome(module.info, result.treatment))
    if result.sharing is not None:
        run.sharing.append(result.sharing)
    down = _encode(context, module, module.module.down_key, result.down)
    up = _encode(context, module, module.module.up_key, result.up)
    written = Written(_rounded(context, result.down), _rounded(context, result.up))
    record_module(run, module, fix, ref, written, corrected=result.treatment is Treatment.CORRECT)
    return down, up


def _rounded(context: _Context, values: torch.Tensor) -> torch.Tensor:
    """`values` as float32 after the cast to the output precision: what the file will hold."""
    return values.to(context.plan.precision.torch_dtype).to(torch.float32)


def _encode(
    context: _Context, module: FixModule, key: str, values: torch.Tensor
) -> "ReadableBuffer":
    """The bytes of one matrix in the output precision, and the loss they cost in the tally."""
    precision = context.plan.precision
    try:
        encoded = encode_tensor(values, precision, path=context.dest, name=key)
    except PrecisionOverflow as error:
        raise _damaged(context, module, overflow=True) from error
    except PrecisionError as error:
        raise _damaged(context, module, overflow=False) from error
    context.run.tally.add(encoded)
    return encoded.data


def _damaged(context: _Context, module: FixModule, *, overflow: bool) -> FixResultDamaged:
    """`overflow`: finite numbers that do not fit the output precision; else NaN or infinity."""
    if overflow:
        what = f"numbers that do not fit {context.plan.precision.value}"
        advice = (
            "Nothing was written. Write the fixed LoRA in fp32 (bf16 holds much larger numbers "
            "than fp16), or lower the amount"
        )
    else:
        what = "NaN or infinite numbers"
        advice = (
            "Nothing was written. Check the two LoRAs with the analyze command: they may hold "
            "values no normal LoRA has"
        )
    return FixResultDamaged(
        message(
            context.plan.paths[FIXED],
            f"the module {short_text(module.info.module)} would be written with {what}, so the "
            "file would contain damaged values",
            advice,
        )
    )


def _stored_bytes(
    context: _Context, module: FixModule
) -> tuple["ReadableBuffer", "ReadableBuffer"]:
    """A module with NaN or infinity as it is stored, cast to the output type. The values that are
    already not finite are copied as they are (the report says so); a finite value that the cast
    would turn into infinity is `FixResultDamaged`, as it is for a corrected module."""
    reader = context.readers[FIXED]
    out = []
    for key in (module.module.down_key, module.module.up_key):
        values = reader.read(key, require_finite=False)
        converted = values.to(context.plan.precision.torch_dtype).contiguous()
        if bool((torch.isfinite(values) & ~torch.isfinite(converted)).any()):
            raise _damaged(context, module, overflow=True)
        out.append(memoryview(converted.view(torch.uint8).numpy()))
    return out[0], out[1]
