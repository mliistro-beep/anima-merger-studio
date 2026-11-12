"""The header part of the LoRA analysis: what the keys, shapes and alpha scalars show.

No tensor data is read here (the alpha scalars were read by `identify_lora`, they are tiny):

- every module becomes a `ModuleRow` with its group, block, component, rank, alpha and scale
  (alpha / rank, the factor ComfyUI applies), DiT modules first and then the text encoder ones;
- the rank distribution and the per-group summaries;
- `ss_network_dim` and `ss_network_alpha` of the metadata against what the modules have. The
  loaders read the shapes and the alpha tensors and ignore these keys, so a disagreement is a
  note about the training tool, not about the weights (certain);
- the generation, chosen like the `remap` command does (given, remap stamp, or a guess) and
  flagged when it was not given.
"""

import statistics
from collections import Counter
from pathlib import Path

from anima_merger.core.arch import GENERATIONS, LoraTarget
from anima_merger.core.lora_analysis_types import (
    GROUPS,
    DeclaredNetwork,
    GenerationChoice,
    GenerationHow,
    GroupName,
    GroupSummary,
    ModuleRow,
    RankCount,
    RankDistribution,
)
from anima_merger.core.lora_format import IdentifiedLora, ParsedLora
from anima_merger.core.lora_setting import read_setting
from anima_merger.core.messages import message
from anima_merger.core.remap_lora_source import resolve_source
from anima_merger.core.remap_stamp import read_stamp
from anima_merger.core.safety_lora import alpha_findings
from anima_merger.core.safety_types import Code, Finding, Reliability, warning

DIM_KEY = "ss_network_dim"
NETWORK_ARGS_KEY = "ss_network_args"
_ARGS_NOTE = (
    "; if the training used different ranks per module (see ss_network_args), this is expected"
)
_STAMP_UNREADABLE = (
    "The file has a remap stamp (anima_merger.remapped_*) that cannot be read, so it is ignored. "
    "The stamp is plain metadata; give the generation yourself if you know it"
)
_RELIABILITY: dict[GenerationHow, Reliability] = {
    "given": Reliability.CERTAIN,
    "stamp": Reliability.PROBABLE,
    "guess": Reliability.TO_VERIFY,
}


def module_group(target: LoraTarget) -> GroupName:
    """The group of the analysis a module belongs to (see `GroupName`)."""
    if target.part == "text_encoder":
        return "text_encoder"
    if target.component == "adaln":
        return "adaln"
    if target.block is not None:
        return "blocks"
    return "llm_adapter" if target.group == "llm_adapter" else "other"


def module_rows(parsed: ParsedLora) -> tuple[ModuleRow, ...]:
    """One row per module: the DiT ones in layout order, then the text encoder ones."""
    return tuple(
        ModuleRow(
            module=module.target.module,
            group=module_group(module.target),
            block=module.target.block,
            component=module.target.component,
            rank=module.rank,
            alpha=module.alpha,
            alpha_source=module.alpha_source,
            scale=module.scale,
        )
        for module in (*parsed.modules, *parsed.text_encoder_modules)
    )


def group_summaries(rows: tuple[ModuleRow, ...]) -> tuple[GroupSummary, ...]:
    """Modules and rank range per group, in the order of `GROUPS`; empty groups are left out."""
    summaries = []
    for group in GROUPS:
        ranks = [row.rank for row in rows if row.group == group]
        if ranks:
            summaries.append(GroupSummary(group, len(ranks), min(ranks), max(ranks)))
    return tuple(summaries)


def rank_distribution(rows: tuple[ModuleRow, ...]) -> RankDistribution | None:
    """Minimum, median, maximum and the number of modules of each rank; None without modules."""
    ranks = [row.rank for row in rows]
    if not ranks:
        return None
    counts = tuple(RankCount(rank, n) for rank, n in sorted(Counter(ranks).items()))
    return RankDistribution(min(ranks), float(statistics.median(ranks)), max(ranks), counts)


def declared_network(parsed: ParsedLora, rows: tuple[ModuleRow, ...]) -> DeclaredNetwork:
    """`ss_network_dim` and `ss_network_alpha` against the modules."""
    setting = read_setting(parsed.metadata, DIM_KEY, "int")
    dim = None if setting is None or setting.value is None else int(setting.value)
    alphas = [row.alpha for row in rows]
    written = parsed.metadata_alpha
    return DeclaredNetwork(
        dim_declared=dim,
        dim_unreadable=setting is not None and setting.value is None,
        dim_matches=None if dim is None else all(row.rank == dim for row in rows),
        alpha_declared=written,
        alpha_unreadable=parsed.metadata_alpha_unreadable,
        alpha_matches=None
        if parsed.metadata_alpha is None
        else not parsed.metadata_alpha_disagrees,
        alpha_min=min(alphas, default=0.0),
        alpha_max=max(alphas, default=0.0),
    )


def network_findings(
    lora: IdentifiedLora, rows: tuple[ModuleRow, ...], network: DeclaredNetwork
) -> tuple[Finding, ...]:
    """The finding about the alpha of the metadata (the one of the safety checks) and the one
    about its dimension."""
    findings = list(alpha_findings(lora))
    if network.dim_matches is False and network.dim_declared is not None:
        differing = [row for row in rows if row.rank != network.dim_declared]
        args_note = _ARGS_NOTE if NETWORK_ARGS_KEY in lora.parsed.metadata else ""
        findings.append(
            warning(
                Code.DIM_METADATA_DISAGREES,
                message(
                    lora.parsed.path,
                    f"the metadata of this LoRA says ss_network_dim {network.dim_declared}, but "
                    f"{len(differing)} of its {len(rows)} modules have another rank (for "
                    f"example rank {differing[0].rank}); the loaders (ComfyUI, Krita) read the "
                    "shapes of the tensors and ignore the metadata, and so does this app",
                    "Trust the rank of the modules, as the other programs do; the metadata is "
                    "only a note of the training tool" + args_note,
                ),
            )
        )
    return tuple(findings)


def generation_choice(path: Path, verdict: IdentifiedLora, given: int | None) -> GenerationChoice:
    """The generation to read the LoRA for and how it was decided.

    `given` wins; else the remap stamp of the file; else the smallest generation that holds the
    blocks, which is only a guess. InvalidSourceGeneration for a `given` that is not a known
    generation or is below what the blocks need.
    """
    stamp, unreadable = read_stamp(verdict.parsed.metadata)
    choice = resolve_source(path, verdict, given, stamp)
    how: GenerationHow = "given" if given is not None else "guess"
    if choice.from_stamp:
        how = "stamp"
    notes = (*choice.warnings, *((_STAMP_UNREADABLE,) if unreadable else ()))
    return GenerationChoice(
        blocks=choice.blocks,
        label=GENERATIONS[choice.blocks].label,
        how=how,
        flagged=how != "given",
        notes=notes,
        reliability=_RELIABILITY[how],
    )
