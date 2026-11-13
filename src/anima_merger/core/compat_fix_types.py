"""The results of the conflict fix: frozen, plain data (str, int, float, tuples), no torch.

Everything measured is a number computed on the weights (certain). The measures of a pair are
those of the compatibility check (`core.compat_types.PairMeasures`, computed with the same code
by `core.compat_aggregate.pair_measures`), taken twice: BEFORE the fix, with the reference and
the LoRA to fix at strength 1 and no block weights, and AFTER it, on what is written (the numbers
after the cast to the output precision). Reference is the LoRA 0 of the pair and the LoRA to fix
the LoRA 1.

A `FixCell` is one place of the DiT: all of it, a main block, or a component. Its `energy_before`
and `energy_after` are the squared norms of the update of the LoRA to fix over all its modules in
the cell, so `remaining` (after over before) is the share of that LoRA that is left. The text
encoder is not in any cell: its modules are copied (converted if the output precision is
different).
"""

from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.compat_types import ModuleProblem, PairMeasures
from anima_merger.core.recipe_lora_fix import LoraFixRecipe
from anima_merger.core.safety_types import Finding


@dataclass(frozen=True)
class FixCell:
    """The pair before and after the fix in one cell, and the energy of the fixed LoRA."""

    before: PairMeasures
    after: PairMeasures
    energy_before: float
    energy_after: float

    @property
    def remaining(self) -> float | None:
        """energy after / energy before; None where the LoRA to fix has no update."""
        return self.energy_after / self.energy_before if self.energy_before > 0.0 else None


@dataclass(frozen=True)
class FixBlock:
    """One main block of the generation."""

    block: int
    cell: FixCell


@dataclass(frozen=True)
class FixComponent:
    """A component of the main blocks (self_attn, cross_attn, mlp, adaln) or a group outside
    them (llm_adapter...)."""

    component: str
    cell: FixCell


@dataclass(frozen=True)
class FixCounts:
    """What happened to each module of the LoRA to fix (every module is counted once)."""

    corrected: int  # the matrix of the side (`up` or `down`) was changed
    copied_only_fixed: int  # the reference has no such module
    copied_text_encoder: int
    copied_outside_blocks: int  # shared, but not in the blocks chosen
    copied_no_update: int  # one of the two has no update there (alpha 0 or all zeros)
    copied_amount_zero: int  # shared, copied because the amount is 0
    left_out_problem: int  # copied because of a problem (see `problems`)

    @property
    def total(self) -> int:
        return (
            self.corrected
            + self.copied_only_fixed
            + self.copied_text_encoder
            + self.copied_outside_blocks
            + self.copied_no_update
            + self.copied_amount_zero
            + self.left_out_problem
        )


@dataclass(frozen=True)
class LoraFixReport:
    """What the fix did, measured; see `core.compat_fix`."""

    target_blocks: int
    reference_name: str
    fix_name: str
    amount: float
    directions: int | str  # "all" or how many directions per module
    side: str  # "output": only `up` changed; "input": only `down` changed
    blocks: tuple[int, ...] | None  # None: every block
    precision: str  # of the written file: fp32, bf16 or fp16
    total: FixCell
    by_block: tuple[FixBlock, ...]
    by_component: tuple[FixComponent, ...]
    low_blocks: tuple[int, ...]  # blocks with less than `LOW_REMAINING` of the fixed LoRA left
    counts: FixCounts
    problems: tuple[ModuleProblem, ...]  # lora 0 is the reference, 1 the LoRA to fix
    findings: tuple[Finding, ...]
    reliability_note: str
    # Input side only (None on the output side or when no module was corrected): the share of the
    # `down` energy of the LoRA to fix inside the input directions of the reference, and the
    # share unrelated LoRAs would have by chance. See `core.compat_fix_thresholds`.
    input_share: float | None = None
    input_chance: float | None = None

    @property
    def changed(self) -> bool:
        return self.counts.corrected > 0


@dataclass(frozen=True)
class LoraFixCheck:
    """A dry run: everything computed, nothing written. `estimated_bytes` is the file size."""

    report: LoraFixReport
    recipe: LoraFixRecipe
    estimated_bytes: int


@dataclass(frozen=True)
class LoraFixResult:
    """A run: the report, the recipe written in the file, and the file."""

    report: LoraFixReport
    recipe: LoraFixRecipe
    path: Path
    size_bytes: int
