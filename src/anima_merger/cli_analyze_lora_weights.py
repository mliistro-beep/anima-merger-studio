"""The weights part of the `analyze` text for a plain LoRA: norms, shares, the terminal heatmap,
effective rank, zero and negligible modules. Plain strings, no printing, no I/O, no torch.

Every number is certo for the file (measured on its tensors). What a block does on Anima is not
known: the heatmap says where the update is, not what it changes (da verificare su Anima).
"""

import math
import statistics
from collections.abc import Sequence

from anima_merger.cli_analyze_format import plural
from anima_merger.cli_format import percent, safe_text
from anima_merger.core.analyze_types import NameList
from anima_merger.core.lora_analysis_types import CellRow, LoraAnalysis, ModuleRow, WeightMeasures
from anima_merger.core.lora_analysis_views import by_block, by_component

BAR_WIDTH = 40
_BAR = "#"
_MAX_SHOWN_NAMES = 20


def names_text(items: NameList) -> str:
    """The first names of a list, with how many more there are."""
    shown = ", ".join(safe_text(name) for name in items.shown[:_MAX_SHOWN_NAMES])
    more = items.total - min(len(items.shown), _MAX_SHOWN_NAMES)
    return f"{shown} and {more} more" if more > 0 else shown


def bar(share: float, strongest: float) -> str:
    """`#` characters, `BAR_WIDTH` for the strongest block, at least one for any energy."""
    if not (math.isfinite(share) and math.isfinite(strongest)) or share <= 0.0 or strongest <= 0.0:
        return ""
    return _BAR * max(1, round(BAR_WIDTH * share / strongest))


def _heatmap_lines(weights: WeightMeasures) -> list[str]:
    blocks = by_block(weights)
    strongest = max((entry.share for entry in blocks), default=0.0)
    width = len(str(max(len(blocks) - 1, 0)))
    lines = ["  Share of the DiT energy per block (the bar is scaled to the strongest block):"]
    for index, entry in enumerate(blocks):
        pct = percent(entry.share)
        lines.append(
            f"    block {index:>{width}}  {pct:>6}  {bar(entry.share, strongest)}".rstrip()
        )
    return lines


def _component_lines(weights: WeightMeasures) -> list[str]:
    lines = ["  Share of the DiT energy per component (the main blocks added):"]
    lines += [
        f"    {name:<11} {percent(entry.share):>6}" for name, entry in by_component(weights).items()
    ]
    return lines


def _outside_line(cells: Sequence[CellRow]) -> str:
    shares: dict[str, float] = {}
    for cell in cells:
        if cell.block is None and cell.target_group is not None:
            shares[cell.target_group] = shares.get(cell.target_group, 0.0) + cell.share
    if not shares:
        return "  Outside the main blocks: none"
    parts = ", ".join(f"{safe_text(name)} {percent(share)}" for name, share in shares.items())
    return f"  Outside the main blocks (share of the DiT energy): {parts}"


def _norm_line(weights: WeightMeasures) -> str:
    dit = f"DiT norm {weights.dit_norm:.6g} ({plural(weights.dit_modules, 'module', 'modules')})"
    encoder = weights.text_encoder
    if encoder.modules == 0:
        return f"  {dit}; no text encoder modules"
    count = plural(encoder.modules, "module", "modules")
    return f"  {dit}; text encoder norm {encoder.norm:.6g} ({count})"


def weights_lines(weights: WeightMeasures) -> list[str]:
    """The `Weights` section."""
    lines = [
        "Weights (measured on the tensors, certo as numbers; what each block does on Anima is "
        "da verificare su Anima):",
        _norm_line(weights),
        *_component_lines(weights),
        *_heatmap_lines(weights),
        _outside_line(weights.cells),
    ]
    if weights.unreadable.total:
        lines.append(
            f"  Modules that could not be read: {weights.unreadable.total} "
            f"({names_text(weights.unreadable)})"
        )
    return lines


def _ranks_of(modules: Sequence[ModuleRow], level: int) -> list[int]:
    values = [row.effective_rank_90 if level == 90 else row.effective_rank_95 for row in modules]
    return [value for value in values if value]  # None: not measured; 0: no update


def effective_rank_lines(analysis: LoraAnalysis) -> list[str]:
    """Effective rank at 90% and 95% of the energy: median and maximum over the modules."""
    lines = [
        "Effective rank (the smallest rank that holds 90% or 95% of the energy of a module; "
        "certo as numbers):"
    ]
    for level in (90, 95):
        ranks = _ranks_of(analysis.modules, level)
        if not ranks:
            lines.append(f"  {level}%: no module with an update could be measured")
            continue
        lines.append(
            f"  {level}%: median {statistics.median(ranks):g}, max {max(ranks)} "
            f"(over {plural(len(ranks), 'module', 'modules')} with an update)"
        )
    return lines


def zero_lines(weights: WeightMeasures) -> list[str]:
    """Modules whose update is exactly zero or negligible, with the first names."""
    if weights.zero_modules == 0 and weights.negligible.total == 0:
        return ["Zero and negligible modules: none"]
    return [
        f"Zero and negligible modules: {weights.zero_modules} with a norm of exactly 0; "
        f"{weights.negligible.total} negligible in all, the zero ones included (a norm below "
        f"{weights.near_zero_threshold:.3g}, a small fraction of the largest module norm "
        f"{weights.max_module_norm:.6g})",
        f"  {names_text(weights.negligible)}",
    ]
