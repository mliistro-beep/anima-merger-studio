"""From the measured modules to the rows of the report: pairs, blocks, components, totals.

No torch: it adds up the records of `core.compat_module`. Sums use `math.fsum`. The cosine is
the energy-weighted one (the sum of the inner products over the square root of the product of
the summed energies of the two LoRAs) on the modules both LoRAs have. The overlap is averaged
with the energy of the weaker LoRA of each module as weight: a module counts as much as the
weaker LoRA changes it, because that bounds what the overlap can do there (a geometric mean
would still give weight to a module that one LoRA hardly touches). The total strength is
measured on all the modules of the cell.
"""

import math
from collections.abc import Callable, Sequence

from anima_merger.core.compat_module import ModuleMeasure
from anima_merger.core.compat_types import (
    BlockRow,
    Combined,
    CombinedBlock,
    ComponentRow,
    LoraFacts,
    PairMeasures,
    PromptReading,
    worst_light,
)
from anima_merger.core.compat_verdict import (
    adjusted_overlap,
    cosine_light,
    is_significant,
    overlap_light,
    strength_light,
    sum_factor,
)

Select = Callable[[ModuleMeasure], bool]
COMPONENT_ORDER = ("self_attn", "cross_attn", "mlp", "adaln")


def _energy(modules: Sequence[ModuleMeasure], lora: int) -> float:
    return math.fsum(m.energies.get(lora, 0.0) for m in modules)


def _ratio(total: float, norms: Sequence[float]) -> float | None:
    biggest = max(norms, default=0.0)
    return math.sqrt(max(total, 0.0)) / biggest if biggest > 0.0 else None


def pair_measures(modules: Sequence[ModuleMeasure], a: int, b: int) -> PairMeasures:
    """The measures of the pair (a < b) over `modules`; see the module text."""
    energy_a, energy_b = _energy(modules, a), _energy(modules, b)
    common = [m for m in modules if (a, b) in m.pairs]
    dot = math.fsum(m.pairs[(a, b)].dot for m in common)
    common_a, common_b = _energy(common, a), _energy(common, b)
    cosine = None
    if common_a > 0.0 and common_b > 0.0:
        cosine = min(max(dot / (math.sqrt(common_a) * math.sqrt(common_b)), -1.0), 1.0)
    weights = math.fsum(m.pairs[(a, b)].weight for m in common)
    overlap = chance = None
    if weights > 0.0:
        overlap = math.fsum(
            m.pairs[(a, b)].weight * (m.pairs[(a, b)].overlap or 0.0) for m in common
        )
        chance = math.fsum(m.pairs[(a, b)].weight * (m.pairs[(a, b)].chance or 0.0) for m in common)
        overlap, chance = overlap / weights, chance / weights
    norms = (math.sqrt(energy_a), math.sqrt(energy_b))
    ratio = _ratio(energy_a + energy_b + 2.0 * dot, norms)
    adjusted = adjusted_overlap(overlap, chance)
    return PairMeasures(len(common), norms[0], norms[1], cosine, overlap, chance, adjusted, ratio)


def lora_facts(
    index: int,
    name: str,
    made_for: int,
    remapped: bool,
    strength: float,
    triggers: tuple[str, ...],
    modules: Sequence[ModuleMeasure],
) -> LoraFacts:
    """The facts of one LoRA from the modules it has an update in."""
    mine = [m for m in modules if index in m.energies]
    dit = [m for m in mine if m.info.part == "dit"]
    text = [m for m in mine if m.info.part == "text_encoder"]
    dit_energy = _energy(dit, index)
    kv = [m for m in dit if m.info.kv]
    adaln = [m for m in dit if m.info.adaln]

    def share(items: Sequence[ModuleMeasure]) -> float:
        return _energy(items, index) / dit_energy if dit_energy > 0.0 else 0.0

    return LoraFacts(
        index=index,
        name=name,
        made_for_blocks=made_for,
        remapped=remapped,
        strength=strength,
        dit_modules=len(dit),
        dit_energy=dit_energy,
        dit_norm=math.sqrt(dit_energy),
        text_encoder_modules=len(text),
        text_encoder_energy=_energy(text, index),
        kv_energy=_energy(kv, index),
        kv_share=share(kv),
        adaln_modules=len(adaln),
        adaln_energy=_energy(adaln, index),
        adaln_share=share(adaln),
        likely_triggers=triggers,
    )


def block_rows(
    dit: Sequence[ModuleMeasure], a: LoraFacts, b: LoraFacts, blocks: int
) -> tuple[BlockRow, ...]:
    """One row per block of the target generation for the pair (a, b)."""
    rows = []
    for block in range(blocks):
        here = [m for m in dit if m.info.block == block]
        share_a = _energy(here, a.index) / a.dit_energy if a.dit_energy > 0.0 else 0.0
        share_b = _energy(here, b.index) / b.dit_energy if b.dit_energy > 0.0 else 0.0
        significant = is_significant((share_a, share_b), blocks)
        measures = pair_measures(here, a.index, b.index)
        rows.append(
            BlockRow(
                block,
                share_a,
                share_b,
                significant,
                measures,
                cosine_light(measures.cosine) if significant else None,
                overlap_light(measures.overlap_adjusted) if significant else None,
                strength_light(measures.strength_ratio) if significant else None,
            )
        )
    return tuple(rows)


def component_rows(dit: Sequence[ModuleMeasure], a: int, b: int) -> tuple[ComponentRow, ...]:
    """The four components of the main blocks, then each group outside them that has modules."""
    names = list(COMPONENT_ORDER)
    for m in dit:
        name = m.info.cell[1]
        if m.info.block is None and name not in names:
            names.append(name)
    return tuple(
        ComponentRow(name, pair_measures([m for m in dit if m.info.cell[1] == name], a, b))
        for name in names
    )


def prompt_reading(dit: Sequence[ModuleMeasure], a: LoraFacts, b: LoraFacts) -> PromptReading:
    kv = [m for m in dit if m.info.kv]
    return PromptReading(a.kv_share, b.kv_share, pair_measures(kv, a.index, b.index))


def combined(dit: Sequence[ModuleMeasure], facts: Sequence[LoraFacts], blocks: int) -> Combined:
    """The sum of all the updates against the strongest one, and against the touched base."""
    factor = sum_factor(len(facts))
    has_base = any(m.base_energy is not None for m in dit)

    def over(items: Sequence[ModuleMeasure]) -> tuple[float | None, float | None, float | None]:
        total = math.fsum(m.sum_energy for m in items)
        ratio = _ratio(total, [math.sqrt(_energy(items, f.index)) for f in facts])
        with_base = [m for m in items if m.base_energy is not None]
        base = math.fsum(m.base_energy or 0.0 for m in with_base)
        relative = None
        if base > 0.0:
            relative = math.sqrt(max(math.fsum(m.sum_energy for m in with_base), 0.0) / base)
        return ratio, relative, math.sqrt(base) if has_base else None

    rows = []
    for block in range(blocks):
        here = [m for m in dit if m.info.block == block]
        ratio, relative, _ = over(here)
        shares = [
            _energy(here, f.index) / f.dit_energy if f.dit_energy > 0.0 else 0.0 for f in facts
        ]
        crowded = sum(1 for share in shares if is_significant((share,), blocks)) >= 2
        light = strength_light(ratio, factor) if crowded else None
        rows.append(CombinedBlock(block, ratio, relative, light))
    ratio, relative, base_norm = over(dit)
    total_light = strength_light(ratio, factor)
    light = worst_light([x for x in [total_light, *(row.light for row in rows)] if x is not None])
    unread = sum(1 for m in dit if has_base and m.energies and m.base_energy is None)
    return Combined(ratio, relative, base_norm, unread, tuple(rows), total_light, light)
