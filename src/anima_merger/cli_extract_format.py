"""The text of the `extract` command and the rows of its CSV.

Plain strings only (no printing, no I/O). Everything that comes from a file or from the user goes
through `safe_text`, and the echo shows every resolved value in the form the user can type back.
Imports the core result types, so it is imported only when the command runs.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.cli_format import format_size, safe_text
from anima_merger.cli_lora_merge_format import spread_words
from anima_merger.cli_op_format import csv_number, written_line
from anima_merger.core.escape import csv_text_cell
from anima_merger.core.lora_extract_plan import ExtractPlan
from anima_merger.core.lora_extract_request import ExtractGroup, LoraExtractRequest
from anima_merger.core.lora_extract_result import (
    BlockChange,
    ExtractCheck,
    ExtractedModule,
    ExtractSummary,
    LoraExtractResult,
)
from anima_merger.core.safety_types import LoadedCheckpoint

CSV_COLUMNS = ("module", "group", "block", "rank", "energy_kept", "relative_change")
BLOCKS_SHOWN = 5
_GROUP_WORDS = {
    ExtractGroup.ATTN_MLP: "attention and MLP",
    ExtractGroup.ADALN: "adaLN",
    ExtractGroup.LLM_ADAPTER: "llm_adapter",
}
_WORK = (
    "  Work: it reads both checkpoints whole, module by module. Measured on a real pair: about 2 "
    "minutes on CPU for two 4 GB checkpoints at rank 32, hashes included (probabile); hashing "
    "reads them once more (--no-hash skips it)"
)
_DEFAULT_MAXIMUM = " (the default; raise it with --rank, for example --rank 128)"


def csv_rows(modules: Sequence[ExtractedModule]) -> list[list[str]]:
    """One row per module; `energy_kept` is the share from 0 to 1, empty when not known, and
    `relative_change` the size of the difference over the size of the base weight."""
    return [
        [
            csv_text_cell(item.module),
            item.group.value,
            "" if item.block is None else str(item.block),
            str(item.rank),
            csv_number(item.energy_share),
            csv_number(item.change),
        ]
        for item in modules
    ]


def _checkpoint_line(label: str, loaded: LoadedCheckpoint) -> str:
    variant = loaded.model.variant
    kind = "no variant" if variant is None else f"variant {variant.label}"
    return (
        f"  {label}: {safe_text(loaded.header.path.name)}  {loaded.model.block_count} blocks, "
        f"prefix {safe_text(loaded.model.prefix)}, {safe_text(kind)}"
    )


def _precision_text(request: LoraExtractRequest, plan: ExtractPlan) -> str:
    if request.precision is not None:
        return f"{plan.precision.value} (as you said)"
    return f"{plan.precision.value} (the widest stored type of the tuned model)"


def understood_lines(
    request: LoraExtractRequest, plan: ExtractPlan, dest: Path, *, rank_given: bool
) -> list[str]:
    """What the command understood: the two checkpoints, the rule, the options, the output."""
    groups = [_GROUP_WORDS[group] for group in ExtractGroup if group in request.include]
    return [
        "Extract: a LoRA from the difference of two checkpoints (tuned minus base)",
        _checkpoint_line("Base (A)", plan.prepared.base),
        _checkpoint_line("Tuned (B)", plan.prepared.tuned),
        "  Direction: the LoRA is added to the base to get towards the tuned model; with the two "
        "swapped you would get the opposite LoRA",
        f"  Groups: {', '.join(groups)}",
        f"  Rule: {request.rule.describe()}"
        + (_DEFAULT_MAXIMUM if request.rule.is_dynamic and not rank_given else ""),
        f"  Format: {request.file_format}",
        f"  Precision: {_precision_text(request, plan)}",
        f"  Hash of the checkpoints: {'yes' if request.hash_sources else 'no (--no-hash)'}",
        f"  Output: {safe_text(str(dest))}",
        _WORK,
    ]


def check_summary(errors: int, warnings: int) -> str:
    """The last line of `--check`."""
    found = (
        f"{errors} error{'' if errors == 1 else 's'} and "
        f"{warnings} warning{'' if warnings == 1 else 's'}"
    )
    if errors:
        return f"Check failed: {found}. The extraction would not start. Nothing was created."
    return f"Check passed: {found}. Nothing was created."


def spread_text(summary: ExtractSummary) -> str:
    """`min 2, median 3.5, max 8`."""
    ranks = summary.ranks
    return spread_words(ranks.min, ranks.median, ranks.max)


def check_lines(check: ExtractCheck) -> list[str]:
    """What the headers say about the extraction (the weights are not read)."""
    summary = check.summary
    return [
        f"Candidate modules: {summary.candidates}",
        f"Ranks: {spread_text(summary)}",
        f"Size of the LoRA: at most about {format_size(check.estimated_bytes)} (exact for a "
        "fixed rank when no module is identical)",
        "No weight was read: the identical modules, the ranks of a dynamic rule, the energy and "
        "the change of each block are known only after the extraction.",
    ]


def _energy_lines(result: LoraExtractResult) -> list[str]:
    summary = result.summary
    if summary.energy_share is None:
        return []
    recorded = (
        "It is recorded in the recipe."
        if result.recipe.energy_kept is not None
        else "With a fixed rank it is shown here but the recipe does not record the energy."
    )
    return [
        f"Energy kept: {summary.energy_share:.1%} overall (the share of the squared size of the "
        "difference that the rank holds; the measure is certo, what the loss does to the images "
        f"is da verificare su Anima). {recorded}",
        "Modules that keep the least energy:",
        *(
            f"  {safe_text(item.module)}  {(item.energy_share or 0.0):.1%}"
            for item in summary.weakest
        ),
    ]


def _block_lines(title: str, blocks: Sequence[BlockChange]) -> list[str]:
    return [
        f"{title} (relative to the weight of the base):",
        *(f"  block {item.block}  {item.relative_change:.2%}" for item in blocks),
    ]


def _change_lines(summary: ExtractSummary) -> list[str]:
    if not summary.blocks:
        return []
    ordered = sorted(summary.blocks, key=lambda item: item.relative_change)
    return [
        *_block_lines("Blocks that changed most", ordered[::-1][:BLOCKS_SHOWN]),
        *_block_lines("Blocks that changed least", ordered[:BLOCKS_SHOWN]),
    ]


def result_lines(result: LoraExtractResult, size: int | None, *, warned: bool) -> list[str]:
    """The end of an extraction: the file, the numbers and where the recipe is."""
    summary = result.summary
    lines = [
        written_line(result.path, size),
        f"Modules: {summary.extracted} extracted of {summary.candidates} candidates; "
        f"{summary.identical} identical in the two checkpoints, left out",
        f"Ranks: {spread_text(summary)}",
        f"Size: {format_size(summary.size_bytes)}",
        *_energy_lines(result),
        *_change_lines(summary),
        "The recipe is saved inside the file: see it with 'anima-merger recipe FILE'.",
    ]
    if warned:
        lines.append("See the warnings above for what is unverified.")
    return lines
