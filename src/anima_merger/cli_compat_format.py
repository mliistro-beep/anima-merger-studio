"""The text of `compat`, as plain strings."""

from collections.abc import Sequence

from anima_merger.cli_compat_advice import (
    finding_lines,
    problem_lines,
    reminder_lines,
    suggestion_lines,
)
from anima_merger.cli_compat_blocks import block_map_lines
from anima_merger.cli_compat_sum import base_lines, combined_lines
from anima_merger.cli_compat_table import number, pair_label, table
from anima_merger.cli_format import percent, safe_text
from anima_merger.cli_lora_groups import LoraGroup
from anima_merger.cli_op_format import RELIABILITY_LABELS
from anima_merger.core.compat_types import CompatReport, LoraFacts
from anima_merger.core.safety_types import Reliability


def overall_lines(report: CompatReport) -> list[str]:
    """The overall light and why it is not green."""
    lines = [
        f"Overall light: {report.light.value} "
        f"(measures: {RELIABILITY_LABELS[Reliability.CERTAIN]}; what the light means for the "
        f"images: {RELIABILITY_LABELS[Reliability.TO_VERIFY]})"
    ]
    if not report.reasons:
        lines.append(
            "  No sign of conflict was measured (this is not a promise about the images: see "
            "the reminder at the end)"
        )
    lines += [f"  - {safe_text(reason.text)}" for reason in report.reasons]
    return lines


def _generation(item: LoraFacts, target: int) -> str:
    moved = f" (moved to {target} blocks in memory)" if item.remapped else ""
    return f"made for {item.made_for_blocks} blocks{moved}"


def _lora_line(item: LoraFacts, target: int) -> str:
    triggers = ", ".join(safe_text(word) for word in item.likely_triggers) or "none found"
    encoder = (
        f", text encoder modules: {item.text_encoder_modules}" if item.text_encoder_modules else ""
    )
    return (
        f"  LoRA {item.index + 1}: {safe_text(item.name)}, strength {item.strength:g}, "
        f"{_generation(item, target)}, prompt (k/v) share {percent(item.kv_share)}, "
        f"adaLN share {percent(item.adaln_share)}{encoder}, likely triggers: {triggers}"
    )


def lora_lines(report: CompatReport) -> list[str]:
    """One line per LoRA."""
    return [
        f"LoRAs ({len(report.loras)}):",
        *(_lora_line(item, report.target_blocks) for item in report.loras),
    ]


_PAIR_HEADER = ("pair", "cosine", "overlap", "adjusted", "chance", "strength", "light")


def pair_lines(report: CompatReport) -> list[str]:
    """The table of the pairs: the measures over the whole transformer and the light."""
    rows = [_PAIR_HEADER]
    for pair in report.pairs:
        m = pair.total
        rows.append(
            (
                pair_label(pair),
                number(m.cosine, "+.3f"),
                number(m.overlap, ".2f"),
                number(m.overlap_adjusted, ".2f"),
                number(m.chance, ".2f"),
                number(m.strength_ratio, ".2f"),
                pair.light.value,
            )
        )
    return [
        "Pairs:",
        *table(rows),
        "  overlap is the raw value, adjusted is the part above chance and chance is what "
        "unrelated directions would give; strength is the size of the sum over the strongest "
        "alone",
    ]


def compat_lines(
    report: CompatReport, *, all_pairs: bool = False, groups: Sequence[LoraGroup] | None = None
) -> list[str]:
    """Every section of the report in order; `groups` are the `--lora` groups, for the ready
    command of a conflict fix."""
    sections = (
        overall_lines(report),
        lora_lines(report),
        pair_lines(report),
        block_map_lines(report, all_pairs=all_pairs),
        combined_lines(report),
        base_lines(report),
        suggestion_lines(report, groups),
        finding_lines(report),
        problem_lines(report),
        reminder_lines(),
    )
    shown = [section for section in sections if section]
    return [
        line for number, section in enumerate(shown) for line in ([""] if number else []) + section
    ]
