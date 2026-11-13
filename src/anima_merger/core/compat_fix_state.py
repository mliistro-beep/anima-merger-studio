"""What a conflict fix collects while it runs, and what it says about each module (no torch).

`FixRun` is the one mutable object of the operation, on purpose. The module loop of
`core.compat_fix_tensors` (which needs torch) is a generator that `write_safetensors` drives, so
it cannot return a result: it appends to these lists as it goes, and `core.compat_fix_report`
(which has no torch) reads them when the loop has ended. Everything in them is a plain number or a
frozen record, so torch never reaches the report.

`before` and `after` hold the measures (`core.compat_measures.measure_module`, the code of the
compatibility check) of every DiT module of the pair in the same order, the reference being the
LoRA 0 and the LoRA to fix the LoRA 1; `after` is measured on the values as they are written.
`damaged` names the modules of the LoRA to fix copied with NaN or infinite numbers in them.
`sharing` has one `InputSharing` for each module corrected on the input side.
"""

from dataclasses import dataclass, field

from anima_merger.core.compat_fix_plan import Treatment
from anima_merger.core.compat_module import ModuleInfo, ModuleMeasure
from anima_merger.core.compat_types import ModuleProblem
from anima_merger.core.precision import LossTally


@dataclass(frozen=True)
class ModuleOutcome:
    """What was done to one module of the LoRA to fix."""

    info: ModuleInfo
    treatment: Treatment


@dataclass(frozen=True)
class InputSharing:
    """How much of the `down` matrix of the LoRA to fix in one module lies inside the input
    directions of the reference: the energies (squared norms) of that part, of the whole matrix
    and of the part unrelated matrices would have by chance (the whole times directions / inputs).
    """

    shared: float
    total: float
    chance: float


@dataclass
class FixRun:
    """Everything a run counts and measures as it goes; see the module text."""

    outcomes: list[ModuleOutcome] = field(default_factory=list)
    before: list[ModuleMeasure] = field(default_factory=list)
    after: list[ModuleMeasure] = field(default_factory=list)
    corrected_after: list[ModuleMeasure] = field(default_factory=list)
    problems: list[ModuleProblem] = field(default_factory=list)
    damaged: list[str] = field(default_factory=list)  # modules of the fixed LoRA with NaN or inf
    sharing: list[InputSharing] = field(default_factory=list)  # input side, corrected modules
    tally: LossTally = field(default_factory=LossTally)
