"""Measure the pair of a conflict fix, module by module, before and after (needs torch).

The measures are those of the compatibility check (`core.compat_measures.measure_module`), with
the two LoRAs at strength 1 and no block weights; "after" is measured on the values as they are
written, after the cast to the output precision. They go to the lists of `FixRun`.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from anima_merger.core.compat_fix_load import Loaded, Read, factors_of
from anima_merger.core.compat_fix_plan import FIXED, REFERENCE, FixModule
from anima_merger.core.compat_fix_state import FixRun
from anima_merger.core.compat_measures import Factors, measure_module, prepare_factors
from anima_merger.core.compat_module import ModuleInfo, ModuleMeasure

__all__ = ["Written", "measure_reference_only", "record_module"]


@dataclass(frozen=True, eq=False)
class Written:
    """The matrices of a module as float32, after the cast to the output precision."""

    down: torch.Tensor
    up: torch.Tensor


def measure_reference_only(run: FixRun, info: ModuleInfo, loaded: Read) -> None:
    """A module only the reference has counts in the strength of the pair, before and after."""
    factors = factors_of(loaded)
    measure = measure_module(info, {} if factors is None else {REFERENCE: factors}, None)
    run.before.append(measure)
    run.after.append(measure)


def record_module(
    run: FixRun,
    module: FixModule,
    fix: Read,
    ref: Read | None,
    written: Written | None,
    *,
    corrected: bool = False,
) -> None:
    """Measure the pair in this module before and after, and add both to `run`."""
    if module.info.part != "dit":
        return
    parts: dict[int, Factors] = {}
    reference = factors_of(ref)
    if reference is not None:
        parts[REFERENCE] = reference
    before_parts = dict(parts)
    fixed = factors_of(fix)
    if fixed is not None:
        before_parts[FIXED] = fixed
    before = measure_module(module.info, before_parts, None)
    after = before
    if written is not None and isinstance(fix, Loaded):
        after = _measure_after(module, fix, parts, written, before)
    run.before.append(before)
    run.after.append(after)
    if corrected:
        run.corrected_after.append(after)


def _measure_after(
    module: FixModule,
    fix: Loaded,
    parts: Mapping[int, Factors],
    written: Written,
    before: ModuleMeasure,
) -> ModuleMeasure:
    if torch.equal(written.down, fix.down) and torch.equal(written.up, fix.up):
        return before  # the file holds the same numbers: the same measures
    factors = prepare_factors(
        written.down, written.up, module.fixed.factor if module.fixed else 0.0
    )
    after_parts = dict(parts)
    if isinstance(factors, Factors):
        after_parts[FIXED] = factors
    return measure_module(module.info, after_parts, None)
