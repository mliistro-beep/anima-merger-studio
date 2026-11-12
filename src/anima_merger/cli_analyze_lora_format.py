"""The text of `analyze` for a LoRA, as plain strings (no printing, no I/O, no torch).

Order: File, Modules, Findings, Weights (norms, shares, heatmap), Effective rank, Zero and
negligible modules, Training settings, Tags, Trigger candidates, Recipe. A header-only run
replaces the weights sections with one line; a variant (LoHa, LoKr...) gets the header sections
and the reason why its weights are not measured.
"""

from collections.abc import Sequence

from anima_merger.cli_analyze_format import plural
from anima_merger.cli_analyze_lora_declared import (
    recipe_lines,
    tags_lines,
    training_lines,
    trigger_lines,
)
from anima_merger.cli_analyze_lora_weights import effective_rank_lines, weights_lines, zero_lines
from anima_merger.cli_format import format_size, safe_text
from anima_merger.cli_op_format import RELIABILITY_LABELS, finding_text
from anima_merger.core.lora_analysis_types import (
    DeclaredNetwork,
    GenerationChoice,
    LoraAnalysis,
    ModuleRow,
    RankDistribution,
)
from anima_merger.core.remap_lora_text import assumed_source
from anima_merger.core.safety_turbo import TurboSign
from anima_merger.core.safety_types import Reliability

_HOW = {
    "given": "given by you",
    "stamp": "taken from the remap stamp of this file; a file can carry a wrong one, so use "
    "--source-blocks N if you know the generation",
    "guess": "a guess: the smallest generation that holds the blocks of the file; use "
    "--source-blocks N if you know the generation",
}
_PROBABLE = f"reliability: {RELIABILITY_LABELS[Reliability.PROBABLE]}"
_MAX_RANKS_SHOWN = 10
_NOT_READ = (
    "Weights: not read (--header-only): no norms, no share per block, no effective rank, no "
    "zero or negligible modules. Run without --header-only to read them"
)


def _parameters(count: int) -> str:
    return plural(count, "parameter", "parameters")


def _generation_line(analysis: LoraAnalysis) -> str:
    choice: GenerationChoice | None = analysis.generation
    if choice is None:
        return "Generation: not decided (a variant has no modules placed on a generation)"
    return (
        f"Generation: {safe_text(choice.label)}, {choice.blocks} blocks "
        f"({_HOW[choice.how]}; reliability: {RELIABILITY_LABELS[choice.reliability]})"
    )


def _turbo_line(sign: TurboSign) -> str:
    where = {
        "file name": "the file name",
        "metadata": f"the metadata ({safe_text(sign.key or '')})",
        "recipe": "the recipe",
    }.get(sign.source, "the file")
    return f"Turbo sign: the word 'turbo' appears in {where} ({_PROBABLE})"


def _note_lines(choice: GenerationChoice) -> list[str]:
    """The notes of the generation choice that add something to the Generation line (the note
    that only says "this is a guess" repeats it)."""
    repeated = assumed_source(choice.blocks) if choice.how == "guess" else None
    return [f"  note: {safe_text(note)}" for note in choice.notes if note != repeated]


def file_lines(analysis: LoraAnalysis) -> list[str]:
    lines = [
        f"File: {safe_text(analysis.file_name)} ({format_size(analysis.size_bytes)}, "
        f"{plural(analysis.tensor_count, 'tensor', 'tensors')}, "
        f"{_parameters(analysis.parameter_count)})",
        f"Format: {analysis.file_format or 'unknown'}",
        _generation_line(analysis),
    ]
    if analysis.generation is not None:
        lines += _note_lines(analysis.generation)
    if analysis.turbo is not None and not analysis.is_plain:
        lines.append(_turbo_line(analysis.turbo))
    lines.append("Storage types:")
    lines += [
        f"  {d.dtype}: {plural(d.tensors, 'tensor', 'tensors')}, {_parameters(d.parameters)}"
        for d in analysis.dtypes
    ]
    return lines


def _number(low: float, high: float) -> str:
    return f"{low:.6g}" if low == high else f"{low:.6g} to {high:.6g}"


def _ranks_text(ranks: RankDistribution) -> str:
    counts = [f"{c.rank}: {plural(c.modules, 'module', 'modules')}" for c in ranks.counts]
    more = len(counts) - _MAX_RANKS_SHOWN
    shown = "; ".join(counts[:_MAX_RANKS_SHOWN]) + (f"; and {more} more ranks" if more > 0 else "")
    return f"  Rank: min {ranks.minimum}, median {ranks.median:g}, max {ranks.maximum} ({shown})"


def _declared(name: str, value: float | None, unreadable: bool, matches: bool | None) -> str:
    if unreadable:
        return f"{name} not readable"
    if value is None:
        return f"{name} not declared"
    verdict = {True: "matches", False: "does not match", None: "not compared"}[matches]
    return f"{name} {value:g} ({verdict})"


def _network_line(network: DeclaredNetwork) -> str:
    dim = _declared("dim", network.dim_declared, network.dim_unreadable, network.dim_matches)
    alpha = _declared(
        "alpha", network.alpha_declared, network.alpha_unreadable, network.alpha_matches
    )
    return (
        f"  Declared in the metadata ({_PROBABLE}; the loaders read the "
        f"shapes, not these keys): {dim}, {alpha}"
    )


def _alpha_lines(rows: Sequence[ModuleRow]) -> list[str]:
    alphas = [row.alpha for row in rows]
    scales = [row.scale for row in rows]
    return [
        f"  Alpha: {_number(min(alphas), max(alphas))}",
        f"  Scale (alpha / rank): {_number(min(scales), max(scales))}",
    ]


def module_lines(analysis: LoraAnalysis) -> list[str]:
    if not analysis.is_plain:
        kinds = ", ".join(analysis.variants)
        return [
            f"Modules: {plural(analysis.anima_modules, 'Anima module', 'Anima modules')} found "
            f"(type: {kinds}); rank and alpha are not read for these types"
        ]
    lines = [f"Modules: {analysis.anima_modules} in total"]
    lines += [
        f"  {g.group:<13} {plural(g.modules, 'module', 'modules')}, "
        f"rank {_number(g.rank_min, g.rank_max)}"
        for g in analysis.groups
    ]
    if analysis.ranks is not None:
        lines += [_ranks_text(analysis.ranks), *_alpha_lines(analysis.modules)]
    if analysis.network is not None:
        lines.append(_network_line(analysis.network))
    return lines


def finding_lines(analysis: LoraAnalysis) -> list[str]:
    if not analysis.findings:
        return ["Findings: none"]
    warnings = [f"warning: {finding_text(f)}" for f in analysis.findings]
    count = plural(len(warnings), "finding", "findings")
    return [f"Findings: {count} (warnings about the file, not errors of this command)", *warnings]


def _weights_section(analysis: LoraAnalysis, *, weights_read: bool) -> list[str]:
    if not analysis.is_plain:
        return [f"Weights: not measured. {safe_text(analysis.weights_note or '')}"]
    if not weights_read or analysis.weights is None:
        return [_NOT_READ]
    return [
        *weights_lines(analysis.weights),
        *effective_rank_lines(analysis),
        *zero_lines(analysis.weights),
    ]


def lora_lines(analysis: LoraAnalysis, *, weights_read: bool) -> list[str]:
    """The whole report of `analyze` for a LoRA."""
    lines = [*file_lines(analysis), *module_lines(analysis)]
    lines += finding_lines(analysis)
    lines += _weights_section(analysis, weights_read=weights_read)
    lines += [
        *training_lines(analysis.training),
        *tags_lines(analysis.tags),
        *trigger_lines(analysis.tags),
        *recipe_lines(analysis.metadata),
    ]
    return lines
