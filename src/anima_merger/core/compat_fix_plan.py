"""The plan of a conflict fix, made from headers alone: what happens to each module.

Every module of the LoRA to fix is in the output with its own keys, shapes and alpha: the fix
changes the values of some `down` matrices and nothing else. The plan says, for each module,
whether it is corrected or copied and why (`Treatment`), from the modules both LoRAs have
(`core.compat_plan.build_tasks`, the modules the compatibility check measures, with the strength
1 and no block weights of the check):

- the text encoder modules are copied (the fix works on the DiT);
- a module the reference does not have is copied (nothing there conflicts);
- a module where either LoRA has no update (an alpha of 0) is copied;
- a module outside the blocks chosen is copied;
- with an amount of 0 every shared module is copied;
- every other shared module is corrected (a reference with all-zero weights is only found when
  the factors are read, and counts as "no update" then).

The modules only the reference has are not written, but are measured like the check does (the
strength of the pair counts all the modules of each LoRA). The output holds, per module of the
fixed LoRA, its alpha (kohya: copied byte for byte), its `down` and its `up`, in the precision
asked for or, by default, the one the LoRA to fix is stored in. Raised, with messages that say
what to do: those of `core.compat_fix_checks` (the generations, the blocks, the sizes, the rank),
`NothingToCorrect` and `UnsupportedStoredType`. No tensor data is read.
"""

from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from pathlib import Path

from anima_merger.core.compat_fix_checks import (
    FIXED,
    REFERENCE,
    check_blocks,
    check_generations,
    check_ranks,
    check_sizes,
)
from anima_merger.core.compat_fix_errors import NothingToCorrect
from anima_merger.core.compat_fix_request import CompatFixRequest
from anima_merger.core.compat_fix_thresholds import NO_AMOUNT
from anima_merger.core.compat_module import ModuleInfo
from anima_merger.core.compat_plan import Item, Task, build_tasks, module_info
from anima_merger.core.io_write import PlannedTensor
from anima_merger.core.lora_format import LoraModule
from anima_merger.core.lora_merge_prepare import PreparedMerge
from anima_merger.core.lora_output_precision import stored_precision
from anima_merger.core.precision import Precision

__all__ = [
    "FIXED",
    "REFERENCE",
    "FixModule",
    "FixPlan",
    "ReferenceOnly",
    "Treatment",
    "build_fix_plan",
]


class Treatment(StrEnum):
    """What happens to a module of the LoRA to fix."""

    CORRECT = "correct"
    ONLY_FIXED = "only_fixed"
    TEXT_ENCODER = "text_encoder"
    OUTSIDE_BLOCKS = "outside_blocks"
    NO_UPDATE = "no_update"
    AMOUNT_ZERO = "amount_zero"
    PROBLEM = "problem"  # only as a result: a problem in the files made it a copy


@dataclass(frozen=True)
class FixModule:
    """One module of the LoRA to fix, as the plan treats it."""

    module: LoraModule  # of the LoRA to fix: its keys
    info: ModuleInfo
    treatment: Treatment
    reference: Item | None  # the reference module, when it has an update there
    fixed: Item | None  # this module, when it has an update
    read_bytes: int  # bytes of factors read for it (both LoRAs)


@dataclass(frozen=True)
class ReferenceOnly:
    """A DiT module only the reference has: it is measured, not written."""

    info: ModuleInfo
    item: Item
    read_bytes: int


@dataclass(frozen=True, eq=False)
class FixPlan:
    """The recognized inputs and what happens to every module; see the module text."""

    prepared: PreparedMerge
    modules: tuple[FixModule, ...]
    reference_only: tuple[ReferenceOnly, ...]
    precision: Precision

    @property
    def paths(self) -> tuple[Path, Path]:
        reference, fixed = (item.entry.header.path for item in self.prepared.loras)
        return reference, fixed

    @property
    def read_bytes(self) -> int:
        """The bytes of factors one pass reads (the stored size of the tensors)."""
        return sum(m.read_bytes for m in self.modules) + sum(
            r.read_bytes for r in self.reference_only
        )

    @cached_property
    def planned(self) -> tuple[PlannedTensor, ...]:
        """The tensors of the output in order: alpha, down, up of every module of the fixed LoRA."""
        header = self.prepared.loras[FIXED].entry.header
        planned: list[PlannedTensor] = []
        for item in self.modules:
            module = item.module
            if module.alpha_key is not None:
                alpha = header.tensors[module.alpha_key]
                planned.append(PlannedTensor(module.alpha_key, alpha.dtype, alpha.shape))
            for key in (module.down_key, module.up_key):
                planned.append(
                    PlannedTensor(key, self.precision.dtype_name, header.tensors[key].shape)
                )
        return tuple(planned)


def build_fix_plan(request: CompatFixRequest, prepared: PreparedMerge) -> FixPlan:
    """The plan of `request` for the recognized LoRAs; see the module text for the errors."""
    check_generations(prepared)
    check_blocks(request, prepared)
    check_sizes(prepared)
    precision = _output_precision(request, prepared)
    tasks = {task.info.module: task for task in build_tasks(prepared)}
    modules = _fix_modules(request, prepared, tasks)
    _check_something_to_correct(request, modules)
    check_ranks(prepared, _rank_pairs(modules))
    in_fixed = {m.module.target.module for m in modules}
    only_reference = tuple(
        ReferenceOnly(
            task.info, task.items[0], _factor_bytes(prepared, REFERENCE, task.items[0].module)
        )
        for name, task in tasks.items()
        if name not in in_fixed and task.info.part == "dit" and task.items[0].lora == REFERENCE
    )
    return FixPlan(prepared, modules, only_reference, precision)


def _fix_modules(
    request: CompatFixRequest, prepared: PreparedMerge, tasks: dict[str, Task]
) -> tuple[FixModule, ...]:
    parsed = prepared.loras[FIXED].source.parsed
    in_reference = {m.target.module for m in prepared.loras[REFERENCE].source.parsed.modules}
    modules = []
    for module in (*parsed.modules, *parsed.text_encoder_modules):
        items = tasks[module.target.module].items if module.target.module in tasks else ()
        found = {item.lora: item for item in items}
        reference, fixed = found.get(REFERENCE), found.get(FIXED)
        info = module_info(module.target)
        treatment = _treatment(
            request, info, module.target.module in in_reference, reference, fixed
        )
        size = _factor_bytes(prepared, FIXED, module) + (
            _factor_bytes(prepared, REFERENCE, reference.module) if reference else 0
        )
        modules.append(FixModule(module, info, treatment, reference, fixed, size))
    return tuple(modules)


def _factor_bytes(prepared: PreparedMerge, lora: int, module: LoraModule) -> int:
    tensors = prepared.loras[lora].entry.header.tensors
    return tensors[module.down_key].nbytes + tensors[module.up_key].nbytes


def _treatment(
    request: CompatFixRequest,
    info: ModuleInfo,
    in_reference: bool,
    reference: Item | None,
    fixed: Item | None,
) -> Treatment:
    if info.part != "dit":
        return Treatment.TEXT_ENCODER
    if not in_reference:
        return Treatment.ONLY_FIXED
    if reference is None or fixed is None:
        return Treatment.NO_UPDATE
    if request.blocks is not None and info.block not in request.blocks:
        return Treatment.OUTSIDE_BLOCKS
    return Treatment.AMOUNT_ZERO if request.amount == NO_AMOUNT else Treatment.CORRECT


_MEASURED_AS_PAIR = frozenset({Treatment.CORRECT, Treatment.AMOUNT_ZERO, Treatment.OUTSIDE_BLOCKS})


def _rank_pairs(modules: tuple[FixModule, ...]) -> list[tuple[LoraModule, LoraModule]]:
    """(module of the reference, module of the LoRA to fix) of every module where both LoRAs have
    an update and the factors are loaded: they are corrected (CORRECT), or only measured (an
    amount of 0, or outside the blocks chosen), and either way a QR and an SVD of both runs on
    them (the directions to remove, the overlap of the pair before and after). The modules that
    are not here have no such work: a text encoder module, one only the LoRA to fix has, and one
    where either LoRA has no update are copied, and a module only the reference has is read for
    its share of the strength, with at most one LoRA in the measure (no pair, so no QR, no SVD,
    only the r x r products of the energy). All of them are read from the headers, before any
    tensor is."""
    return [
        (m.reference.module, m.fixed.module)
        for m in modules
        if m.treatment in _MEASURED_AS_PAIR and m.reference and m.fixed
    ]


def _check_something_to_correct(request: CompatFixRequest, modules: tuple[FixModule, ...]) -> None:
    shared = {Treatment.CORRECT, Treatment.AMOUNT_ZERO, Treatment.OUTSIDE_BLOCKS}
    treatments = {m.treatment for m in modules}
    if not treatments & shared:
        raise NothingToCorrect(
            "the two LoRAs have no module in common where both change the weights, so there is "
            "nothing to correct: they do not conflict in the weights. Use them together as they "
            "are"
        )
    if not treatments & {Treatment.CORRECT, Treatment.AMOUNT_ZERO}:
        chosen = ", ".join(str(b) for b in sorted(request.blocks or ()))
        noun = "block" if len(request.blocks or ()) == 1 else "blocks"
        raise NothingToCorrect(
            "none of the modules the two LoRAs have in common is in the "
            f"{noun} chosen ({noun} {chosen}), so there is nothing to correct. Choose blocks "
            "where both LoRAs have modules, or leave the blocks out to correct all of them"
        )


def _output_precision(request: CompatFixRequest, prepared: PreparedMerge) -> Precision:
    """The precision asked for, else the one the factors of the LoRA to fix are stored in."""
    return stored_precision(request.precision, prepared.loras[FIXED], "fix")
