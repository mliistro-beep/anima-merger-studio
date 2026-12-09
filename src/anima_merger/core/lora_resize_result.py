"""What a LoRA resize reports: the rank of every module before and after, the energy kept, the
sizes, the weakest modules, and the notes for the user.

All of it is measured on the weights or counted, so it is certain; how much a lost share of the
energy shows in the images is to verify on Anima, and the warnings say so. The energy of a module
is the share of the squared size of its update that its new rank holds (see
`core.lora_merge_result`); a module whose rank is not reduced keeps all of it.
"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.core.lora_merge_result import (
    RESIZE_PURPOSE,
    MergeEnergy,
    MergeStats,
    ModuleRanks,
    energy_findings,
)
from anima_merger.core.lora_rank_rules import RankRule
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.core.safety_types import Code, Finding, SafetyReport, messages, warning

WEAKEST_COUNT: Final = 5  # how many modules with the lowest energy are listed


@dataclass(frozen=True)
class ResizeModule:
    """One module: its rank in the LoRA, its rank in the output and the energy kept
    (`energy_share` is None when the factors were not scanned)."""

    module: str
    old_rank: int
    new_rank: int
    energy_share: float | None
    text_encoder: bool


@dataclass(frozen=True)
class RankSpread:
    """The smallest, median and largest rank over the modules."""

    min: int
    median: float
    max: int


@dataclass(frozen=True)
class ResizeSummary:
    """The totals of a resize.

    `size_before` is the size of the source file and `size_after` that of the output (an estimate
    in a check); `energy_share` is the overall share of the energy kept, None without a scan;
    `weakest` the modules with the lowest energy (up to `WEAKEST_COUNT`, empty without a scan);
    `below_request` the modules whose own rank is below the rank asked for (the most the rule may
    give), which keep their own rank because a resize never raises one; `stats` the counts of the
    modules written and left out.
    """

    modules: int
    rank_before: RankSpread
    rank_after: RankSpread
    size_before: int
    size_after: int
    energy_share: float | None
    weakest: tuple[ResizeModule, ...]
    below_request: int
    stats: MergeStats


@dataclass(frozen=True)
class LoraResizeResult:
    """The file written, what the user has to be told, the recipe stored in it and the numbers.

    `text_encoder_unverified` is the number of text encoder modules written: no loader was
    verified to apply them for Anima.
    """

    path: Path
    findings: tuple[Finding, ...]
    recipe: LoraMergeRecipe
    summary: ResizeSummary
    modules: tuple[ResizeModule, ...]
    text_encoder_unverified: int

    @property
    def warnings(self) -> tuple[str, ...]:
        """The messages of the findings, as the CLI prints them."""
        return messages(self.findings)


@dataclass(frozen=True)
class LoraResizeCheck:
    """What `check_lora_resize` found without writing: the report, the numbers and the size.

    `scanned` says whether the factors were read: only then are the energy and (with a dynamic
    rule) the new ranks and the size exact; without it they are the largest the rule can give.
    `warnings` are those the numbers call for, the `report` holds the safety findings.
    """

    report: SafetyReport
    summary: ResizeSummary
    modules: tuple[ResizeModule, ...]
    estimated_bytes: int
    recipe: LoraMergeRecipe
    target_blocks: int
    scanned: bool
    findings: tuple[Finding, ...]

    @property
    def warnings(self) -> tuple[str, ...]:
        """The messages of the findings, as the CLI prints them."""
        return messages(self.findings)


def resize_modules(
    ranks: Sequence[ModuleRanks], energy: MergeEnergy | None
) -> tuple[ResizeModule, ...]:
    """The modules with their ranks; `energy` (same order as `ranks`) adds the shares kept."""
    shares = [None] * len(ranks) if energy is None else [item.share for item in energy.modules]
    return tuple(
        ResizeModule(item.module, item.source_rank, item.rank, share, item.text_encoder)
        for item, share in zip(ranks, shares, strict=True)
    )


def _spread(ranks: Sequence[int]) -> RankSpread:
    return RankSpread(min(ranks), float(statistics.median(ranks)), max(ranks))


def summarize_resize(
    modules: Sequence[ResizeModule],
    *,
    rule: RankRule,
    size_before: int,
    size_after: int,
    energy: MergeEnergy | None,
    stats: MergeStats,
) -> ResizeSummary:
    scanned = sorted(
        (item for item in modules if item.energy_share is not None), key=_share_of_module
    )
    return ResizeSummary(
        len(modules),
        _spread([item.old_rank for item in modules]),
        _spread([item.new_rank for item in modules]),
        size_before,
        size_after,
        None if energy is None else energy.share,
        tuple(scanned[:WEAKEST_COUNT]),
        sum(item.old_rank < rule.max_rank for item in modules),
        stats,
    )


def _share_of_module(item: ResizeModule) -> float:
    return item.energy_share or 0.0


def small_modules_findings(summary: ResizeSummary, rule: RankRule) -> tuple[Finding, ...]:
    """One note, only if the rank asked for is above the own rank of some modules: the request
    cannot be met for them, so they keep their own rank (modules at the rank asked for, or above
    it, are not worth a note)."""
    if not summary.below_request:
        return ()
    asked = (
        f"the most the rule may give ({rule.max_rank})"
        if rule.is_dynamic
        else f"the {rule.max_rank} asked for"
    )
    return (
        warning(
            Code.RESIZE_SMALL_MODULES,
            f"{summary.below_request} of {summary.modules} modules have a rank below {asked}, so "
            "they keep their own rank: a resize never raises a rank (certain: it follows from the "
            "sizes in the file)",
        ),
    )


def check_findings(
    summary: ResizeSummary, energy: MergeEnergy | None, rule: RankRule
) -> tuple[Finding, ...]:
    """The warnings of a check: the energy lost (if scanned) and the note on small modules."""
    lost = () if energy is None else energy_findings(energy, rule, RESIZE_PURPOSE)
    return lost + small_modules_findings(summary, rule)
