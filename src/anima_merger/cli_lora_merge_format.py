"""The text of the `lora-merge` command: what was understood, what was found, what was made.

Plain strings only (no printing, no I/O). Everything that comes from a file or from the user goes
through `safe_text`, and the echo shows every resolved value in the form the user can type back.
"""

import statistics
from collections.abc import Sequence
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.cli_op_format import written_line
from anima_merger.core.lora_merge_prepare import PreparedMerge, PreparedMergeLora
from anima_merger.core.lora_merge_request import LoraMergeRequest, MergeMode
from anima_merger.core.lora_merge_result import LoraMergeResult
from anima_merger.core.weights_text import format_weights

LOWEST_ENERGY_SHOWN = 5
_KEPT = "keep (the type the factors of the first LoRA are stored in)"
_MODE_TEXT = {MergeMode.CONCAT: "concat (the ranks side by side, nothing is lost)"}


def generation_text(item: PreparedMergeLora, target: int) -> str:
    """The generation a LoRA was made for, how that was decided and what is done to fit."""
    text = f"made for {item.made_for} blocks"
    if item.origin.from_stamp:
        text += " (from the remap stamp of the file)"
    elif item.origin.assumed:
        text += " (a guess from its blocks; give --source-blocks if you know it)"
    else:
        text += " (as you said)"
    if item.remapped:
        text += f", moved in memory to the target generation ({target} blocks)"
    return text


def _plural(count: int, word: str) -> str:
    """`1 error`, `2 errors`."""
    return f"{count} {word}{'' if count == 1 else 's'}"


def lora_module_total(request: LoraMergeRequest, prepared: PreparedMerge) -> int:
    """How many modules the LoRAs have in all, the ones that go into the merge being counted:
    the text encoder modules only when the request keeps them."""
    return sum(
        len(item.source.parsed.modules)
        + (len(item.source.parsed.text_encoder_modules) if request.include_text_encoder else 0)
        for item in prepared.loras
    )


def rank_range(low: int, high: int) -> str:
    return str(low) if low == high else f"{low} to {high}"


def lora_ranks(item: PreparedMergeLora) -> str:
    parsed = item.source.parsed
    ranks = [module.rank for module in (*parsed.modules, *parsed.text_encoder_modules)]
    return rank_range(min(ranks), max(ranks))


def understood_lines(request: LoraMergeRequest, prepared: PreparedMerge, dest: Path) -> list[str]:
    """What the command understood: each LoRA, then the options and the destination."""
    count = len(prepared.loras)
    target = prepared.target_blocks
    lines = [f"LoRA merge: {_plural(count, 'LoRA')} ({target} blocks)"]
    for number, item in enumerate(prepared.loras, start=1):
        entry = item.entry
        lines += [
            f"  LoRA {number}: {safe_text(entry.header.path.name)}  strength {entry.strength:g}",
            f"    Weights: {safe_text(format_weights(item.source.weights))}",
            f"    Generation: {generation_text(item, target)}",
            f"    Ranks of its modules: {lora_ranks(item)}",
        ]
    mode = _MODE_TEXT.get(request.mode, f"{request.mode.value} at rank {request.rank}")
    if request.rank_rule is not None:
        mode = f"{request.mode.value}, {request.rank_rule.describe()}"
    precision = _KEPT if request.precision is None else request.precision.value
    lines += [
        f"  Target generation: {target} blocks (the largest among the LoRAs)",
        f"  Mode: {mode}",
        "  Text encoder part: "
        + ("included" if request.include_text_encoder else "left out (--no-te)"),
        f"  Metadata: {request.metadata.value}",
        f"  Format: {request.file_format}",
        f"  Precision: {precision}",
        f"  Hash of the sources: {'yes' if request.hash_sources else 'no (--no-hash)'}",
        f"  Output: {safe_text(str(dest))}",
    ]
    return lines


def check_summary(errors: int, warnings: int) -> str:
    """The last line of `--check`."""
    found = f"{_plural(errors, 'error')} and {_plural(warnings, 'warning')}"
    if errors:
        return f"Check failed: {found}. The LoRA merge would not start. Nothing was created."
    return f"Check passed: {found}. Nothing was created."


def _energy_lines(result: LoraMergeResult) -> list[str]:
    energy = result.energy
    if energy is None:
        return []
    lowest = sorted(energy.modules, key=lambda item: item.share)[:LOWEST_ENERGY_SHOWN]
    return [
        f"Energy kept: {energy.share:.1%} overall (the share of the squared size of the update "
        "that the rank holds; the measure is certo, what the loss does to the images is da "
        "verificare su Anima).",
        "Modules that keep the least energy:",
        *(f"  {safe_text(item.module)}  {item.share:.1%}" for item in lowest),
    ]


def spread_words(low: int, median: float, high: int) -> str:
    """`min 2, median 3.5, max 8`."""
    return f"min {low}, median {median:g}, max {high}"


def spread_of(ranks: Sequence[int]) -> str:
    """The smallest, median and largest of the ranks in words."""
    return spread_words(min(ranks), statistics.median(ranks), max(ranks))


def _ranks_line(result: LoraMergeResult, *, dynamic_rank: bool) -> str:
    stats = result.stats
    if dynamic_rank:
        return f"Ranks of the modules: {spread_of([item.rank for item in result.ranks])}"
    text = rank_range(stats.min_rank, stats.max_rank)
    if stats.min_rank == stats.max_rank:
        return f"Rank of every module: {text}"
    return f"Ranks of the modules: {text}"


def _count_lines(result: LoraMergeResult, total: int, *, dynamic_rank: bool) -> list[str]:
    stats = result.stats
    lines = [
        f"Modules: {stats.modules - stats.text_encoder_modules} of the transformer, "
        f"{stats.text_encoder_modules} of the text encoder",
    ]
    lines.append(_ranks_line(result, dynamic_rank=dynamic_rank))
    if stats.skipped_weight_zero:
        lines.append(
            f"LoRA modules left out: {stats.skipped_weight_zero} of {total} (weight 0 or alpha 0)."
        )
    if stats.skipped_copy_weights:
        lines.append(
            f"LoRA modules left out: {stats.skipped_copy_weights} of {total} "
            "(the weights say to copy the tensor)."
        )
    if result.text_encoder_unverified:
        lines.append(
            f"Text encoder modules written: {result.text_encoder_unverified}. No loader was "
            "verified to apply them for Anima (da verificare su Anima)."
        )
    return lines


def result_lines(
    result: LoraMergeResult,
    size: int | None,
    total: int,
    *,
    warned: bool,
    dynamic_rank: bool = False,
) -> list[str]:
    """The end of a merge: the file, the counts, the energy kept and where the recipe is.

    `total` is the number of LoRA modules in all (see `lora_module_total`); with `dynamic_rank`
    (a rank rule) the ranks are told as min, median and max."""
    lines = [
        written_line(result.path, size),
        *_count_lines(result, total, dynamic_rank=dynamic_rank),
        *_energy_lines(result),
    ]
    lines.append("The recipe is saved inside the file: see it with 'anima-merger recipe FILE'.")
    if warned:
        lines.append("See the warnings above for what is unverified.")
    return lines
