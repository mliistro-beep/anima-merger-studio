"""Put the measured modules together into a `CompatReport` (no torch)."""

import itertools
from collections.abc import Callable, Sequence

from anima_merger.core.analyze_types import shown_name
from anima_merger.core.compat_advice import suggest
from anima_merger.core.compat_aggregate import (
    block_rows,
    combined,
    component_rows,
    lora_facts,
    pair_measures,
    prompt_reading,
)
from anima_merger.core.compat_module import ModuleMeasure
from anima_merger.core.compat_prompt import adaln_findings, likely_triggers, trigger_findings
from anima_merger.core.compat_request import CompatRequest
from anima_merger.core.compat_training import same_training_findings
from anima_merger.core.compat_types import (
    BlockRow,
    Combined,
    CompatReport,
    Light,
    LoraFacts,
    ModuleProblem,
    PairMeasures,
    PairResult,
    Reason,
    worst_light,
)
from anima_merger.core.compat_verdict import (
    cosine_light,
    overlap_light,
    reason_for,
    strength_light,
    verdict_text,
)
from anima_merger.core.lora_findings import (
    remap_findings,
    repeat_findings,
    unique_findings,
    unverified_findings,
)
from anima_merger.core.lora_merge_prepare import PreparedMerge
from anima_merger.core.safety_types import Code, Finding, Reliability, warning
from anima_merger.core.weights import BlockWeights

OPERATION = "compatibility check"


def _named(item: LoraFacts) -> str:
    """`name (LoRA N)`: the same file given twice must read clearly."""
    return f"{item.name} (LoRA {item.index + 1})"


def _reasons(
    a: LoraFacts, b: LoraFacts, total: PairMeasures, significant: Sequence[BlockRow]
) -> tuple[Reason, ...]:
    """The reasons a pair is not green: one per measure at most (see `reason_for`)."""
    names = f"{_named(a)} and {_named(b)}"
    specs: tuple[
        tuple[str, Callable[[PairMeasures], float | None], Callable[[float | None], Light | None]],
        ...,
    ] = (
        ("cosine", lambda m: m.cosine, cosine_light),
        ("overlap", lambda m: m.overlap_adjusted, overlap_light),
        ("strength", lambda m: m.strength_ratio, strength_light),
    )
    found = []
    for measure, pick, light_of in specs:
        places = [
            (row.block, value, light)
            for row in significant
            if (value := pick(row.measures)) is not None and (light := light_of(value)) is not None
        ]
        whole = pick(total)
        reason = reason_for((a.index, b.index), measure, (whole, light_of(whole)), places, names)
        if reason is not None:
            found.append(reason)
    return tuple(found)


def _pair(a: LoraFacts, b: LoraFacts, modules: Sequence[ModuleMeasure], blocks: int) -> PairResult:
    dit = [m for m in modules if m.info.part == "dit"]
    total = pair_measures(dit, a.index, b.index)
    rows = block_rows(dit, a, b, blocks)
    text = pair_measures([m for m in modules if m.info.part == "text_encoder"], a.index, b.index)
    reasons = _reasons(a, b, total, [row for row in rows if row.significant])
    light = worst_light([r.light for r in reasons])
    return PairResult(
        a=a.index,
        b=b.index,
        name_a=a.name,
        name_b=b.name,
        total=total,
        blocks=rows,
        components=component_rows(dit, a.index, b.index),
        prompt=prompt_reading(dit, a, b),
        text_encoder=text if text.modules else None,
        modules_only_a=sum(1 for m in dit if a.index in m.energies and b.index not in m.energies),
        modules_only_b=sum(1 for m in dit if b.index in m.energies and a.index not in m.energies),
        light=light,
        reasons=reasons,
        verdict=verdict_text(light, reasons, f"{_named(a)} and {_named(b)}"),
        total_cosine_light=cosine_light(total.cosine),
        total_overlap_light=overlap_light(total.overlap_adjusted),
        total_strength_light=strength_light(total.strength_ratio),
    )


def _combined_reasons(total: Combined) -> tuple[Reason, ...]:
    """The reason the sum of all the LoRAs is too strong, if it is (three or more LoRAs)."""
    places = [
        (row.block, row.strength_ratio, row.light)
        for row in total.blocks
        if row.strength_ratio is not None and row.light is not None
    ]
    whole = (total.strength_ratio, total.total_light)
    reason = reason_for(None, "strength", whole, places, "All the LoRAs together")
    return () if reason is None else (reason,)


def _findings(
    request: CompatRequest,
    prepared: PreparedMerge,
    facts: Sequence[LoraFacts],
    problems: Sequence[ModuleProblem],
) -> tuple[Finding, ...]:
    found: list[Finding] = []
    for item in prepared.loras:
        found += remap_findings(
            item.entry.header.path,
            item.origin,
            remapped=item.remapped,
            target=prepared.target_blocks,
            variant=None,
            operation=OPERATION,
            target_noun="comparison",
        )
        found += unverified_findings(item.entry.header.path, item.source.parsed)
    found += repeat_findings([e.header.path for e in request.loras])
    found += trigger_findings(facts)
    found += same_training_findings([e.header for e in request.loras])
    found += adaln_findings(facts)
    if any(f.text_encoder_modules for f in facts):
        found.append(
            warning(
                Code.COMPAT_TEXT_ENCODER,
                "some LoRAs change the text encoder: it is measured on its own line (not in the "
                "totals of the DiT). Whether a loader applies those modules for Anima was not "
                "verified; check with a test image",
                Reliability.TO_VERIFY,
            )
        )
    if problems:
        shown = "; ".join(f"{p.name}: {p.module}: {p.problem}" for p in problems[:3])
        found.append(
            warning(
                Code.COMPAT_MODULE_PROBLEM,
                f"{len(problems)} module(s) could not be measured and were left out of the "
                f"sums ({shown}). The file may be damaged: download or save it again",
            )
        )
    return unique_findings(found)


def build_report(
    request: CompatRequest,
    prepared: PreparedMerge,
    modules: Sequence[ModuleMeasure],
    problems: Sequence[ModuleProblem],
) -> CompatReport:
    """The report of the measured modules; see `core.compat_types`."""
    blocks = prepared.target_blocks
    facts = tuple(
        lora_facts(
            index,
            shown_name(item.entry.header.path.name),
            item.made_for,
            item.remapped,
            item.entry.strength,
            likely_triggers(item.entry.header),
            modules,
        )
        for index, item in enumerate(prepared.loras)
    )
    pairs = tuple(
        _pair(facts[a], facts[b], modules, blocks)
        for a, b in itertools.combinations(range(len(facts)), 2)
    )
    dit = [m for m in modules if m.info.part == "dit"]
    total = combined(dit, facts, blocks)
    weights = [
        item.entry.weights if item.entry.weights is not None else BlockWeights(prepared.profile)
        for item in prepared.loras
    ]
    reasons = tuple(r for pair in pairs for r in pair.reasons)
    if len(facts) > 2:
        reasons += _combined_reasons(total)
    light = worst_light([total.light if len(facts) > 2 else Light.GREEN, *(p.light for p in pairs)])
    return CompatReport(
        target_blocks=blocks,
        loras=facts,
        pairs=pairs,
        combined=total,
        light=light,
        reasons=reasons,
        suggestions=suggest(pairs, facts, weights, total),
        findings=_findings(request, prepared, facts, problems),
        problems=tuple(problems),
        modules_measured=len(modules),
        base_given=request.base is not None,
    )
