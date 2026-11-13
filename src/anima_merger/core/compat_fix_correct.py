"""Correct one module of the LoRA to fix on the side asked for (needs torch).

`corrected_module` decides what a module becomes once its factors are read: a copy when it has a
problem or one of the two LoRAs has no update there, otherwise the matrices the side changes (see
`core.compat_fix_math`), and, on the input side, how much of the `down` matrix lies in the input
directions of the reference (`core.compat_fix_state.InputSharing`, for the "same initialisation"
warning). The failures of the computer (a linear algebra failure, no memory left) are not mapped
here but by `core.compat_fix_guard`, around all the work on the module.
"""

from dataclasses import dataclass
from typing import cast

import torch

from anima_merger.core.compat_fix_load import Loaded, Read
from anima_merger.core.compat_fix_math import (
    input_sharing,
    project_down,
    project_up,
    reference_directions,
    reference_output_directions,
)
from anima_merger.core.compat_fix_plan import FixModule, Treatment
from anima_merger.core.compat_fix_request import ALL_DIRECTIONS, OUTPUT_SIDE, CompatFixRequest
from anima_merger.core.compat_fix_state import InputSharing


@dataclass(frozen=True, eq=False)
class Corrected:
    """What a module of the LoRA to fix becomes: its treatment and the matrices to write (float
    tensors; the ones that did not change are the ones read)."""

    treatment: Treatment
    down: torch.Tensor
    up: torch.Tensor
    sharing: InputSharing | None = None


def corrected_module(
    request: CompatFixRequest, module: FixModule, fix: Loaded, ref: Read | None
) -> Corrected:
    """The module as it is written. A failure of the computer is mapped by the caller
    (`core.compat_fix_guard.computing`), for the whole work on the module."""
    if fix.problem is not None or (ref is not None and ref.problem is not None):
        return Corrected(Treatment.PROBLEM, fix.down, fix.up)
    if module.treatment is not Treatment.CORRECT:
        return Corrected(module.treatment, fix.down, fix.up)
    reference = cast(Loaded, ref)  # a module to correct has a reference, and it has no problem
    if reference.energy == 0.0 or fix.energy == 0.0:
        return Corrected(Treatment.NO_UPDATE, fix.down, fix.up)
    return _project(request, reference, fix)


def _project(request: CompatFixRequest, reference: Loaded, fix: Loaded) -> Corrected:
    count = None if request.directions == ALL_DIRECTIONS else int(request.directions)
    if request.side == OUTPUT_SIDE:
        directions = reference_output_directions(reference.down, reference.up, count)
        return Corrected(
            Treatment.CORRECT, fix.down, project_up(fix.up, directions, request.amount)
        )
    directions = reference_directions(reference.down, reference.up, count)
    return Corrected(
        Treatment.CORRECT,
        project_down(fix.down, directions, request.amount),
        fix.up,
        input_sharing(fix.down, directions),
    )
