"""Read the factors of one module of one LoRA for a conflict fix (needs torch).

The result is a `Loaded` (the factors, and the numbers ready to measure), or a `Damaged` when the
tensors hold NaN or infinity (`TensorNotFinite`, the only read error that is a result: a read that
failed for any other reason, such as no memory or a tensor over the size limit, propagates as the
typed error it is and the job stops with nothing written). A `Loaded` has `factors` None, and
says why in `problem`, when the numbers are too large to measure: the values are there, the
module is not measured. Both are results, not errors (see `core.compat_fix_tensors`).
"""

from dataclasses import dataclass

import torch

from anima_merger.core.compat_measures import Factors, prepare_factors
from anima_merger.core.escape import escape_for_record
from anima_merger.core.io_tensor_data import TensorNotFinite, TensorReader
from anima_merger.core.lora_delta import read_factors
from anima_merger.core.lora_delta_source import LoraSource
from anima_merger.core.lora_format import LoraModule

_MAX_PROBLEM_CHARS = 300


@dataclass(frozen=True, eq=False)
class Loaded:
    """The factors of one module of one LoRA, as read, and the numbers ready to measure."""

    down: torch.Tensor
    up: torch.Tensor
    factors: Factors | None
    problem: str | None = None

    @property
    def energy(self) -> float:
        """||dW||^2; 0 when there is no update or it cannot be measured."""
        return 0.0 if self.factors is None else self.factors.energy


@dataclass(frozen=True)
class Damaged:
    """A module with NaN or infinity: there are no values to use."""

    problem: str


Read = Loaded | Damaged


def load_module(
    reader: TensorReader, source: LoraSource, module: LoraModule, factor: float
) -> Read:
    """The factors of `module` read with `reader`; `factor` is alpha / rank times the strength."""
    try:
        down, up = read_factors(reader, source, module)
    except TensorNotFinite as error:  # any other read error stops the job: it is not the values
        return Damaged(escape_for_record(error.problem, limit=_MAX_PROBLEM_CHARS))
    prepared = prepare_factors(down, up, factor)
    if isinstance(prepared, str):
        return Loaded(down, up, None, prepared)
    return Loaded(down, up, prepared)


def factors_of(read: Read | None) -> Factors | None:
    """The measurable factors of a read, or None."""
    return read.factors if isinstance(read, Loaded) else None
