"""Put what a conflict fix measured together into a `LoraFixReport` (no torch).

The records are those of `core.compat_fix_state.FixRun`: the measures of every DiT module of the
pair before and after, in the same order, and what happened to each module of the LoRA to fix.
They are added up with the code of the compatibility check (`core.compat_aggregate`), so the
numbers are the ones `check_compatibility` gives for the pair (reference, LoRA to fix) and for the
pair (reference, written file). The share that remains is the energy of the LoRA to fix after over
before, over the modules of the cell.
"""

import math
from collections.abc import Sequence

from anima_merger.core.analyze_types import shown_name
from anima_merger.core.compat_aggregate import COMPONENT_ORDER, pair_measures
from anima_merger.core.compat_fix_findings import (
    RELIABILITY_NOTE,
    blocks_limited_finding,
    copied_findings,
    nothing_changed_finding,
    overlap_finding,
    problem_findings,
    remaining_findings,
    rounding_findings,
    same_initialisation_findings,
    text_findings,
)
from anima_merger.core.compat_fix_plan import FIXED, FixPlan, Treatment
from anima_merger.core.compat_fix_request import ALL_DIRECTIONS, CompatFixRequest
from anima_merger.core.compat_fix_state import FixRun
from anima_merger.core.compat_fix_thresholds import FULL_AMOUNT, LOW_REMAINING
from anima_merger.core.compat_fix_types import (
    FixBlock,
    FixCell,
    FixComponent,
    FixCounts,
    LoraFixReport,
)
from anima_merger.core.compat_module import ModuleMeasure
from anima_merger.core.lora_findings import remap_findings, unique_findings, unverified_findings
from anima_merger.core.lora_merge_check import name_findings
from anima_merger.core.precision import precision_warnings
from anima_merger.core.safety_types import Code, Finding

OPERATION = "conflict fix"


def _energy(modules: Sequence[ModuleMeasure]) -> float:
    return math.fsum(m.energies.get(FIXED, 0.0) for m in modules)


def _cell(pairs: Sequence[tuple[ModuleMeasure, ModuleMeasure]]) -> FixCell:
    before = [b for b, _ in pairs]
    after = [a for _, a in pairs]
    return FixCell(
        pair_measures(before, 0, 1), pair_measures(after, 0, 1), _energy(before), _energy(after)
    )


def _counts(run: FixRun) -> FixCounts:
    found = [o.treatment for o in run.outcomes]
    return FixCounts(
        corrected=found.count(Treatment.CORRECT),
        copied_only_fixed=found.count(Treatment.ONLY_FIXED),
        copied_text_encoder=found.count(Treatment.TEXT_ENCODER),
        copied_outside_blocks=found.count(Treatment.OUTSIDE_BLOCKS),
        copied_no_update=found.count(Treatment.NO_UPDATE),
        copied_amount_zero=found.count(Treatment.AMOUNT_ZERO),
        left_out_problem=found.count(Treatment.PROBLEM),
    )


def _components(pairs: Sequence[tuple[ModuleMeasure, ModuleMeasure]]) -> tuple[FixComponent, ...]:
    names = list(COMPONENT_ORDER)
    for before, _ in pairs:
        name = before.info.cell[1]
        if before.info.block is None and name not in names:
            names.append(name)
    return tuple(
        FixComponent(name, _cell([p for p in pairs if p[0].info.cell[1] == name])) for name in names
    )


def _input_findings(plan: FixPlan) -> list[Finding]:
    """The findings about the files themselves that a merge or a check gives too."""
    found: list[Finding] = []
    for item in plan.prepared.loras:
        path = item.entry.header.path
        found += remap_findings(
            path,
            item.origin,
            remapped=item.remapped,
            target=plan.prepared.target_blocks,
            variant=None,
            operation=OPERATION,
            target_noun="fix",
        )
        found += unverified_findings(path, item.source.parsed)
    found += name_findings(plan.prepared)
    return found


def build_fix_report(
    request: CompatFixRequest, plan: FixPlan, run: FixRun, metadata_notes: Sequence[str]
) -> LoraFixReport:
    """The report of a fix that ran; see the module text."""
    pairs = list(zip(run.before, run.after, strict=True))
    counts = _counts(run)
    blocks = tuple(
        FixBlock(b, _cell([p for p in pairs if p[0].info.block == b]))
        for b in range(plan.prepared.target_blocks)
    )
    total = _cell(pairs)
    shares = {row.block: row.cell.remaining for row in blocks}
    low = tuple(sorted(b for b, s in shares.items() if s is not None and s < LOW_REMAINING))
    reference, fixed = plan.paths
    share, chance = _input_sharing(run)
    findings = _findings(request, plan, run, counts, total, shares, (share, chance), metadata_notes)
    return LoraFixReport(
        target_blocks=plan.prepared.target_blocks,
        reference_name=shown_name(reference.name),
        fix_name=shown_name(fixed.name),
        amount=float(request.amount),
        directions=request.directions,
        side=request.side,
        blocks=None if request.blocks is None else tuple(sorted(request.blocks)),
        precision=plan.precision.value,
        total=total,
        by_block=blocks,
        by_component=_components(pairs),
        low_blocks=low,
        counts=counts,
        problems=tuple(run.problems),
        findings=findings,
        reliability_note=RELIABILITY_NOTE,
        input_share=share,
        input_chance=chance,
    )


def _input_sharing(run: FixRun) -> tuple[float | None, float | None]:
    """(share, chance) of the `down` energy of the LoRA to fix in the input directions of the
    reference, over the modules corrected on the input side; None when there are none."""
    total = math.fsum(s.total for s in run.sharing)
    if total <= 0.0:
        return None, None
    return math.fsum(s.shared for s in run.sharing) / total, math.fsum(
        s.chance for s in run.sharing
    ) / total


def _findings(
    request: CompatFixRequest,
    plan: FixPlan,
    run: FixRun,
    counts: FixCounts,
    total: FixCell,
    shares: dict[int, float | None],
    sharing: tuple[float | None, float | None],
    metadata_notes: Sequence[str],
) -> tuple[Finding, ...]:
    path = plan.paths[FIXED]
    found = _input_findings(plan)
    found += remaining_findings(path, total.remaining, shares, request.side)
    found += same_initialisation_findings(path, *sharing, total.remaining)
    if counts.corrected:
        found.append(overlap_finding(path, request.side, request.amount, request.directions))
    else:
        found.append(nothing_changed_finding(path, request.amount))
    if request.blocks is not None and counts.corrected and counts.copied_outside_blocks:
        found.append(blocks_limited_finding(path, sorted(request.blocks)))
    if request.amount == FULL_AMOUNT and request.directions == ALL_DIRECTIONS and counts.corrected:
        cosine = pair_measures(run.corrected_after, 0, 1).cosine
        found += rounding_findings(path, plan.precision.value, cosine)
    found += copied_findings(
        path, counts, None if request.blocks is None else sorted(request.blocks)
    )
    found += problem_findings(path, run.problems, run.damaged)
    found += text_findings(Code.FIX_PRECISION_LOSS, precision_warnings(plan.precision, run.tally))
    found += text_findings(Code.FIX_METADATA, metadata_notes)
    return unique_findings(found)
