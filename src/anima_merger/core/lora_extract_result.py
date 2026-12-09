"""What a LoRA extraction reports: per module the rank, the energy kept and how much the module
changed; per block the change; the weakest modules; the notes for the user.

Everything here is measured on the weights or counted, so it is certain; how much a lost share of
the energy shows in the images is to verify on Anima, and the warnings say so.

The energy of a module is the squared Frobenius norm of the difference `B - A`; the share kept is
the part of it that the LoRA holds (see `core.lora_extract_factors`). The change of a module is
`||B - A|| / ||A||` (Frobenius norms): how much the weight moved, relative to its own size. The
change of a block is the same ratio over all its extracted modules together, `sqrt(sum ||D||^2) /
sqrt(sum ||A||^2)`, so a big module weighs more than a small one. A module that is identical in
both checkpoints is not in the LoRA and is only counted.
"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.lora_extract_plan import ExtractPlan, ModuleMeasure, ModulePlan, group_of
from anima_merger.core.lora_extract_request import ExtractGroup
from anima_merger.core.lora_merge_result import ENERGY_WARNING_THRESHOLD
from anima_merger.core.lora_rank_rules import RankRule
from anima_merger.core.lora_resize_result import WEAKEST_COUNT, RankSpread
from anima_merger.core.messages import count_phrase
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
from anima_merger.core.safety_types import (
    Code,
    Finding,
    Reliability,
    SafetyReport,
    messages,
    warning,
)

__all__ = [
    "BlockChange",
    "ExtractCheck",
    "ExtractSummary",
    "ExtractedModule",
    "LoraExtractResult",
    "energy_share",
    "extract_energy_findings",
    "extracted_modules",
    "identical_findings",
    "summarize_extract",
]


@dataclass(frozen=True)
class ExtractedModule:
    """One module of the LoRA. `measure` is None when the weights were not scanned."""

    module: str
    group: ExtractGroup
    block: int | None
    rank: int
    measure: ModuleMeasure | None = None

    @property
    def energy_share(self) -> float | None:
        """The part of the energy of the difference the LoRA keeps, None without a scan."""
        return None if self.measure is None else self.measure.share

    @property
    def change(self) -> float | None:
        """`||B - A|| / ||A||` of the weight, None without a scan or when A is all zeros."""
        measure = self.measure
        if measure is None or measure.base_energy <= 0.0:
            return None
        return float((measure.total / measure.base_energy) ** 0.5)


@dataclass(frozen=True)
class BlockChange:
    """How much the extracted modules of one main block moved, and how many there are."""

    block: int
    relative_change: float
    modules: int


@dataclass(frozen=True)
class ExtractSummary:
    """The totals of an extraction.

    `candidates` are the modules the groups chosen cover, `identical` those left out because the
    weight is the same in both checkpoints, `extracted` those in the LoRA. `energy_share` is the
    overall share of the energy kept (None without a scan), `weakest` the modules with the lowest
    share (up to `WEAKEST_COUNT`), `low` all those below `ENERGY_WARNING_THRESHOLD` (weakest
    first), `blocks` the change of every main block that has a module scanned, `size_bytes` the
    size of the file (an estimate in a check).
    """

    candidates: int
    identical: int
    extracted: int
    ranks: RankSpread
    size_bytes: int
    energy_share: float | None
    weakest: tuple[ExtractedModule, ...]
    low: tuple[ExtractedModule, ...]
    blocks: tuple[BlockChange, ...]


@dataclass(frozen=True)
class LoraExtractResult:
    """The file written, what the user has to be told, the recipe stored in it and the numbers."""

    path: Path
    findings: tuple[Finding, ...]
    recipe: LoraExtractRecipe
    summary: ExtractSummary
    modules: tuple[ExtractedModule, ...]

    @property
    def warnings(self) -> tuple[str, ...]:
        """The messages of the findings, as the CLI prints them."""
        return messages(self.findings)


@dataclass(frozen=True)
class ExtractCheck:
    """What `check_lora_extract` found without writing.

    `scanned` says whether the weights were read: only then are the identical modules, the ranks
    of a dynamic rule, the energy and the size exact; otherwise the size is the largest the
    plan can give. `warnings` are those the numbers call for, `report` holds the safety findings.
    """

    report: SafetyReport
    summary: ExtractSummary
    modules: tuple[ExtractedModule, ...]
    estimated_bytes: int
    recipe: LoraExtractRecipe
    target_blocks: int
    scanned: bool
    findings: tuple[Finding, ...]

    @property
    def warnings(self) -> tuple[str, ...]:
        """The messages of the findings, as the CLI prints them."""
        return messages(self.findings)


def extracted_modules(
    plan: ExtractPlan, measures: Sequence[ModuleMeasure] | None
) -> tuple[ExtractedModule, ...]:
    """The modules of a plan (already without the identical ones); `measures` are the numbers of
    those modules in order, or None when the weights were not scanned."""
    found = [None] * len(plan.modules) if measures is None else list(measures)
    return tuple(
        ExtractedModule(
            module.target.module,
            _group(module),
            module.target.block,
            module.rank,
            measure,
        )
        for module, measure in zip(plan.modules, found, strict=True)
    )


def _group(module: ModulePlan) -> ExtractGroup:
    group = group_of(module.target)
    if group is None:
        raise ValueError(
            f"the module {module.target.module!r} is in no group of modules the extraction "
            "knows (attn_mlp, adaln, llm_adapter). This is a bug of the app: report it"
        )
    return group


def energy_share(measures: Sequence[ModuleMeasure]) -> float | None:
    """The overall share of the energy kept over the modules that differ, None when there are
    none; the one place this number is computed."""
    found = [m for m in measures if not m.identical]
    if not found:
        return None
    total = sum(m.total for m in found)
    return sum(m.kept for m in found) / total if total > 0.0 else 1.0


def summarize_extract(
    modules: Sequence[ExtractedModule], plan: ExtractPlan, size_bytes: int
) -> ExtractSummary:
    """The totals for `modules`, the modules of `plan` (identical ones already removed)."""
    scanned = [item.measure for item in modules if item.measure is not None]
    ranks = [item.rank for item in modules]
    energy = energy_share(scanned)
    ordered = sorted(
        (item for item in modules if item.measure is not None),
        key=lambda item: item.energy_share or 0.0,
    )
    return ExtractSummary(
        plan.candidates,
        plan.identical,
        len(modules),
        RankSpread(min(ranks), float(statistics.median(ranks)), max(ranks)),
        size_bytes,
        energy,
        tuple(ordered[:WEAKEST_COUNT]),
        tuple(item for item in ordered if (item.energy_share or 0.0) < ENERGY_WARNING_THRESHOLD),
        _block_changes(modules),
    )


def _block_changes(modules: Sequence[ExtractedModule]) -> tuple[BlockChange, ...]:
    moved: dict[int, list[ModuleMeasure]] = {}
    for item in modules:
        if item.block is not None and item.measure is not None:
            moved.setdefault(item.block, []).append(item.measure)
    return tuple(
        BlockChange(block, (sum(m.total for m in found) / base) ** 0.5, len(found))
        for block, found in sorted(moved.items())
        if (base := sum(m.base_energy for m in found)) > 0.0
    )


def identical_findings(summary: ExtractSummary) -> tuple[Finding, ...]:
    """One note, only when some modules are the same in both checkpoints."""
    if not summary.identical:
        return ()
    return (
        warning(
            Code.EXTRACT_IDENTICAL_MODULES,
            f"{summary.identical} of {summary.candidates} modules are identical in the two "
            "checkpoints (the weights are exactly the same), so they have no difference to "
            "extract and are not in the LoRA (certain: counted on the weights). No threshold is "
            "used: a module with the smallest difference is extracted",
        ),
    )


def extract_energy_findings(summary: ExtractSummary, rule: RankRule) -> tuple[Finding, ...]:
    """The warning for the modules that keep less than the threshold, in plain words."""
    if not summary.low or summary.energy_share is None:
        return ()
    where = f"At rank {rule.max_rank}" if not rule.is_dynamic else f"With {rule.describe()}"
    weakest = summary.low[0]
    keeping = count_phrase("module keeps", "modules keep", [item.module for item in summary.low])
    text = (
        f"{where}, {keeping} less than {ENERGY_WARNING_THRESHOLD:.0%} of the energy of the "
        f"difference between the two checkpoints (the weakest, {weakest.module}, keeps "
        f"{weakest.energy_share:.1%}; overall {summary.energy_share:.1%}). The energy is the "
        "share of the squared size of the difference (tuned minus base) that the LoRA holds, "
        "measured on the float32 weights before the rounding to the output type, which comes on "
        "top of it (for bf16 or fp16); the rest is not in the LoRA (certain, it is measured on "
        "the weights). With a flat spectrum (a difference spread over many directions) the "
        "randomized decomposition used for large modules can keep a little less than the best "
        "possible at that rank. How much that changes the images is to verify on Anima. Use a "
        "higher rank, or a rule that keeps more (sv_fro with a higher share)"
    )
    return (warning(Code.EXTRACT_ENERGY_LOST, text, Reliability.TO_VERIFY),)
