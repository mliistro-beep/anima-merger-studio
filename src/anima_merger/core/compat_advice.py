"""Practical suggestions from a compatibility report (no torch). Each has a reliability label.

- `lower_strength` when the sum is too strong: for a pair, in the whole DiT or in any block where
  both LoRAs have a real share; for three or more LoRAs, the sum of all of them (limits scaled
  by `sum_factor`). The ratio |sum| / (largest single norm) is not monotonic in the strength of
  a LoRA (it grows while that LoRA is the weaker one and falls when it takes over), so the safe
  scale is searched, not solved in one formula: the largest scale below 1 for which every judged
  cell is under the green limit. It is found for each LoRA alone, from the norms and inner
  products the report already has (the Gram matrix of each cell), and the suggestion lowers the
  LoRA that needs the smallest relative change (a tie goes to the later one). Scaling all the
  LoRAs by the same factor would not change the ratio, so for a sum one LoRA is chosen, the one
  whose smallest reduction fixes it. The value is rounded toward zero to two decimals, so it
  stays under the limit (checked again at the rounded value). When lowering any single LoRA is
  not enough, the suggestion says so and gives no value. The new ratio is certain; that it
  removes the damage in the images is only probable.
- `limit_blocks`: when the cosine or the overlap (above chance) light the pair in some blocks,
  the block weights of B (its own, with those blocks at 0) in the syntax of the app, for the
  generation the LoRAs end up in. Only when B keeps at least `MIN_KEPT_SHARE` of its own DiT
  energy outside those blocks; otherwise it would be nearly switched off and the suggestion is
  to lower its strength instead (no value: lowering does not change a cosine). To verify on
  Anima.
- `distinct_triggers`: the pair shares a likely trigger word and reads the prompt through
  overlapping directions (k/v overlap above chance at or above the green limit).
- `fix_conflict`: the cosine or the overlap light of the pair is not green in the whole DiT or in
  a block both LoRAs have a real share of (the same condition as `limit_blocks`): offer the
  conflict fix (`anima-merger compat-fix`), which writes one LoRA again without the part of its
  update that lies along the other. `lora` is ALWAYS the second LoRA of the pair (`pair.b`, the
  one `limit_blocks` and `distinct_triggers` pick too) and `other`, the first, is the reference
  that stays; the text says that swapping `--keep` and `--fix` does the opposite. Not offered
  when the two LoRAs were made for different generations (the fix does not remap), nor when the
  total cosine of the pair is above `FIX_MAX_COSINE` (nearly the same thing: almost nothing of
  the fixed LoRA would remain). Nothing is measured here: the text is a prediction (with the
  default settings of the fix the cosine and the overlap go to about 0 in the corrected modules,
  by construction; the report of `compat-fix` measures it), and that the images improve is to
  verify on Anima. It says that the strengths and block weights given to `compat` are not part
  of the fix, and, for three or more LoRAs, that each line fixes one pair and the fixed LoRAs may
  still collide with each other.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from anima_merger.core.compat_prompt import shared_triggers
from anima_merger.core.compat_types import (
    LIGHT_ORDER,
    Combined,
    Light,
    LoraFacts,
    PairResult,
    Suggestion,
)
from anima_merger.core.compat_verdict import (
    FIX_MAX_COSINE,
    OVERLAP_YELLOW_FROM,
    STRENGTH_YELLOW_FROM,
    block_ranges,
    sum_factor,
)
from anima_merger.core.safety_types import Reliability
from anima_merger.core.weights import BlockWeights
from anima_merger.core.weights_errors import InvalidWeightRange
from anima_merger.core.weights_text import format_weights

MIN_KEPT_SHARE: Final = 0.4
OTHERS: Final = -1  # `Suggestion.other` of a sum of three or more LoRAs
_GRID = 1000
_BISECTIONS = 60
_ROUNDING = 100  # strengths are given to two decimals

Gram = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class _Cell:
    """The norms and inner products of the LoRAs involved in one block or in the whole DiT."""

    where: str  # "" for the whole DiT, else "in block N"
    gram: Gram


def ratio_of(gram: Gram, scales: Sequence[float]) -> float:
    """|sum of the scaled updates| over the largest scaled norm, from the Gram matrix."""
    size = len(scales)
    squared = math.fsum(
        scales[i] * scales[j] * gram[i][j] for i in range(size) for j in range(size)
    )
    biggest = max(scales[i] * math.sqrt(gram[i][i]) for i in range(size))
    return math.sqrt(max(squared, 0.0)) / biggest if biggest > 0.0 else 1.0


def ratio_after_scaling(norm_a: float, norm_b: float, dot: float, scale: float) -> float:
    """|A + s B| over the larger of |A| and |s B|, from the norms and the inner product."""
    return ratio_of(((norm_a**2, dot), (dot, norm_b**2)), (1.0, scale))


def _under(cells: Sequence[_Cell], limit: float, scales: Sequence[float]) -> bool:
    return all(ratio_of(cell.gram, scales) < limit for cell in cells)


def _largest_safe_scale(
    cells: Sequence[_Cell], limit: float, index: int, size: int
) -> float | None:
    """The largest scale below 1 of LoRA `index` that keeps every cell under `limit`; 1.0 if
    nothing needs fixing; None when no scale does it."""

    def ok(scale: float) -> bool:
        scales = [1.0] * size
        scales[index] = scale
        return _under(cells, limit, scales)

    if ok(1.0):
        return 1.0
    for step in range(1, _GRID + 1):
        high = 1.0 - (step - 1) / _GRID
        low = 1.0 - step / _GRID
        if ok(low):
            break
    else:
        return None
    for _ in range(_BISECTIONS):
        middle = (low + high) / 2
        low, high = (middle, high) if ok(middle) else (low, middle)
    return low


def safe_scale(norm_a: float, norm_b: float, dot: float, limit: float) -> float:
    """The largest scale of B in [0, 1] that keeps the ratio of a pair under `limit` (1 when it
    already is, 0 if no scale above 0 does)."""
    cell = _Cell("", ((norm_a**2, dot), (dot, norm_b**2)))
    found = _largest_safe_scale([cell], limit, 1, 2)
    return 0.0 if found is None else found


def _dot(ratio: float, norm_a: float, norm_b: float) -> float:
    """The inner product of two updates from their norms and the ratio of their sum."""
    return (ratio**2 * max(norm_a, norm_b) ** 2 - norm_a**2 - norm_b**2) / 2.0


def _pair_cells(pair: PairResult) -> list[_Cell]:
    cells = [("in the whole model", pair.total)]
    cells += [(f"in block {row.block}", row.measures) for row in pair.blocks if row.significant]
    found = []
    for where, m in cells:
        ratio = 1.0 if m.strength_ratio is None else m.strength_ratio
        dot = _dot(ratio, m.norm_a, m.norm_b)
        found.append(_Cell(where, ((m.norm_a**2, dot), (dot, m.norm_b**2))))
    return found


def _sum_cells(pairs: Sequence[PairResult], combined: Combined, size: int) -> list[_Cell]:
    by_pair = {(p.a, p.b): p for p in pairs}
    wanted = [(None, "in the whole model")] + [
        (row.block, f"in block {row.block}") for row in combined.blocks if row.light is not None
    ]
    cells = []
    for block, where in wanted:
        gram = [[0.0] * size for _ in range(size)]
        for (a, b), pair in by_pair.items():
            m = pair.total if block is None else pair.blocks[block].measures
            dot = 0.0 if m.strength_ratio is None else _dot(m.strength_ratio, m.norm_a, m.norm_b)
            gram[a][a], gram[b][b] = m.norm_a**2, m.norm_b**2
            gram[a][b] = gram[b][a] = dot
        cells.append(_Cell(where, tuple(tuple(row) for row in gram)))
    return cells


def _choose(
    cells: Sequence[_Cell], limit: float, involved: Sequence[LoraFacts]
) -> tuple[LoraFacts, float | None]:
    """The LoRA whose smallest reduction fixes every cell and its new strength; when none can be
    lowered enough, the strongest LoRA and None."""
    best: tuple[float, LoraFacts, float] | None = None
    for position, facts in enumerate(involved):
        scale = _largest_safe_scale(cells, limit, position, len(involved))
        if scale is None or facts.strength == 0.0:
            continue
        wanted = math.trunc(facts.strength * scale * _ROUNDING) / _ROUNDING
        scales = [1.0] * len(involved)
        scales[position] = wanted / facts.strength
        if wanted == 0.0 or not _under(cells, limit, scales):
            continue
        change = 1.0 - wanted / facts.strength
        if best is None or change <= best[0] + 1e-12:
            best = (change, facts, wanted)
    if best is None:
        return max(involved, key=lambda f: f.dit_energy), None
    return best[1], best[2]


def _worst(cells: Sequence[_Cell], size: int) -> _Cell:
    return max(cells, key=lambda cell: round(ratio_of(cell.gram, [1.0] * size), 9))


def _strength_text(
    names: str, cells: Sequence[_Cell], involved: Sequence[LoraFacts], limit: float
) -> str:
    worst = _worst(cells, len(involved))
    ratio = ratio_of(worst.gram, [1.0] * len(involved))
    return (
        f"{names} add up to {ratio:.2f} times the strongest alone {worst.where} (limit {limit:.2f})"
    )


def _lower(
    names: str,
    cells: Sequence[_Cell],
    involved: Sequence[LoraFacts],
    limit: float,
    other: int,
) -> Suggestion | None:
    if _under(cells, limit, [1.0] * len(involved)):
        return None
    head = _strength_text(names, cells, involved, limit)
    chosen, wanted = _choose(cells, limit, involved)
    label = f"{chosen.name} (LoRA {chosen.index + 1})"
    if wanted is None:
        text = (
            f"{head}: lowering this LoRA alone is not enough ({label} is the strongest): use "
            "fewer of these LoRAs together, or lower several of them"
        )
        return Suggestion("lower_strength", chosen.index, other, text, Reliability.PROBABLE)
    text = (
        f"{head}: lower {label} from {chosen.strength:g} to {wanted:g} to bring it under the "
        "limit (the sum is measured; that the images improve is probable)"
    )
    return Suggestion(
        "lower_strength", chosen.index, other, text, Reliability.PROBABLE, strength=wanted
    )


def _pair_strength(pair: PairResult, facts: Sequence[LoraFacts]) -> Suggestion | None:
    involved = (facts[pair.a], facts[pair.b])
    names = f"{pair.name_a} (LoRA {pair.a + 1}) and {pair.name_b} (LoRA {pair.b + 1})"
    found = _lower(names, _pair_cells(pair), involved, STRENGTH_YELLOW_FROM, OTHERS)
    if found is None:
        return None
    other = pair.a if found.lora == pair.b else pair.b
    return Suggestion(
        found.kind, found.lora, other, found.text, found.reliability, strength=found.strength
    )


def _sum_strength(
    pairs: Sequence[PairResult], combined: Combined, facts: Sequence[LoraFacts]
) -> Suggestion | None:
    if len(facts) < 3 or combined.light is Light.GREEN:
        return None
    limit = STRENGTH_YELLOW_FROM * sum_factor(len(facts))
    cells = _sum_cells(pairs, combined, len(facts))
    return _lower("All the LoRAs together", cells, facts, limit, OTHERS)


def _conflict_blocks(pair: PairResult) -> tuple[int, ...]:
    return tuple(
        row.block
        for row in pair.blocks
        if row.significant
        and any(
            light is not None and LIGHT_ORDER[light] > LIGHT_ORDER[Light.GREEN]
            for light in (row.cosine_light, row.overlap_light)
        )
    )


def _limited_weights(weights: BlockWeights, blocks: Sequence[int]) -> BlockWeights:
    """`weights` with these blocks at 0, as ranges where the weights allow, else block by block."""
    runs: list[list[int]] = []
    for block in sorted(blocks):
        if runs and block == runs[-1][1] + 1:
            runs[-1][1] = block
        else:
            runs.append([block, block])
    result = weights
    for first, last in runs:
        try:
            result = result.with_range(first, last, 0.0)
        except InvalidWeightRange:
            for block in range(first, last + 1):
                result = result.with_block(block, 0.0)
    return result


def _blocks_suggestion(
    pair: PairResult, b_weights: BlockWeights, has_strength: bool
) -> Suggestion | None:
    conflict = _conflict_blocks(pair)
    if not conflict:
        return None
    kept = math.fsum(row.share_b for row in pair.blocks if row.block not in conflict)
    where = block_ranges(conflict)
    if kept < MIN_KEPT_SHARE:
        if has_strength:
            return None
        text = (
            f"{pair.name_a} and {pair.name_b} collide in blocks {where} and {pair.name_b} (LoRA "
            f"{pair.b + 1}) has most of its change there: limiting it to the other blocks would "
            f"leave only {kept:.0%} of it. Lower its strength, or use only one of the two "
            "(the collision is measured; the effect on the images is to verify on Anima)"
        )
        return Suggestion("lower_strength", pair.b, pair.a, text, Reliability.TO_VERIFY)
    weights = _limited_weights(b_weights, conflict)
    text = (
        f"{pair.name_a} and {pair.name_b} collide in blocks {where}: limit {pair.name_b} (LoRA "
        f"{pair.b + 1}) to the other blocks with these block weights: {format_weights(weights)} "
        "(the collision is measured; that this fixes the images is to verify on Anima)"
    )
    return Suggestion(
        "limit_blocks",
        pair.b,
        pair.a,
        text,
        Reliability.TO_VERIFY,
        blocks=conflict,
        weights_text=format_weights(weights),
    )


def _trigger_suggestion(pair: PairResult, facts: Sequence[LoraFacts]) -> Suggestion | None:
    shared = shared_triggers(facts[pair.a], facts[pair.b])
    overlap = pair.prompt.measures.overlap_adjusted
    if not shared or overlap is None or overlap < OVERLAP_YELLOW_FROM:
        return None
    words = ", ".join(repr(word) for word in shared)
    text = (
        f"{pair.name_a} and {pair.name_b} probably share the trigger word {words} and read the "
        f"prompt through overlapping directions (overlap above chance {overlap:.2f}): use "
        "distinct trigger words, or do not put both in one prompt (to verify on Anima)"
    )
    return Suggestion("distinct_triggers", pair.b, pair.a, text, Reliability.TO_VERIFY)


def _collides(pair: PairResult) -> bool:
    totals = (pair.total_cosine_light, pair.total_overlap_light)
    return bool(_conflict_blocks(pair)) or any(
        light is not None and LIGHT_ORDER[light] > LIGHT_ORDER[Light.GREEN] for light in totals
    )


_FIX_NOT_PART = (
    "The strengths and block weights given to compat are not part of the fix: it works on the "
    "LoRAs as they are, and you still apply strengths and weights when you use the result."
)
_FIX_MANY = (
    "Each line of this kind fixes one pair, and the fixed LoRAs may still collide with each "
    "other: measure again with compat."
)


def _fix_offered(pair: PairResult, facts: Sequence[LoraFacts]) -> bool:
    """A collision between two LoRAs of one generation that the fix can still help: not when the
    total cosine says they are nearly the same thing (see `FIX_MAX_COSINE`)."""
    cosine = pair.total.cosine
    if cosine is not None and abs(cosine) > FIX_MAX_COSINE:
        return False
    return facts[pair.a].made_for_blocks == facts[pair.b].made_for_blocks and _collides(pair)


def _fix_suggestion(pair: PairResult, facts: Sequence[LoraFacts]) -> Suggestion | None:
    if not _fix_offered(pair, facts):
        return None
    blocks = _conflict_blocks(pair)
    where = f"in blocks {block_ranges(blocks)}" if blocks else "in the whole model"
    fixed, kept = facts[pair.b], facts[pair.a]
    text = (
        f"{pair.name_a} (LoRA {pair.a + 1}) and {pair.name_b} (LoRA {pair.b + 1}) collide "
        f"{where}: the conflict fix (the compat-fix command) writes {fixed.name} (LoRA "
        f"{pair.b + 1}) again as a new LoRA without the part of its update that lies along "
        f"{kept.name} (LoRA {pair.a + 1}), which stays as it is; to keep {fixed.name} and fix "
        f"{kept.name} instead, swap --keep and --fix. With the default settings (output side, "
        "full amount, every direction) the cosine goes to 0 and the overlap to about 0 in the "
        "corrected modules, by construction; the report of compat-fix measures it. That the "
        f"images improve is to verify on Anima. {_FIX_NOT_PART}"
    )
    if len(facts) >= 3:
        text = f"{text} {_FIX_MANY}"
    return Suggestion("fix_conflict", pair.b, pair.a, text, Reliability.TO_VERIFY)


def suggest(
    pairs: Sequence[PairResult],
    facts: Sequence[LoraFacts],
    weights: Sequence[BlockWeights],
    combined: Combined,
) -> tuple[Suggestion, ...]:
    """The suggestions for all the pairs and for the sum; `weights` are the block weights of
    each LoRA, for the generation the LoRAs end up in."""
    found: list[Suggestion | None] = []
    for pair in pairs:
        strength = _pair_strength(pair, facts)
        found += [
            strength,
            _blocks_suggestion(pair, weights[pair.b], strength is not None),
            _trigger_suggestion(pair, facts),
            _fix_suggestion(pair, facts),
        ]
    found.append(_sum_strength(pairs, combined, facts))
    return tuple(item for item in found if item is not None)
