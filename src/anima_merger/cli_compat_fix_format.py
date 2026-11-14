"""The text of the `compat-fix` command: what was understood, the report, what to do next.

Plain strings only (no printing, no I/O). Everything that comes from a file or from the user goes
through `safe_text`, and the echo shows every resolved value in the form the user can type back.
Imports the core result types, so it is imported only when the command runs.
"""

from pathlib import Path

from anima_merger.cli_compat_advice import findings_section, module_problem_lines
from anima_merger.cli_compat_fix_table import table_lines
from anima_merger.cli_format import safe_text
from anima_merger.cli_lora_merge_format import generation_text, lora_ranks
from anima_merger.cli_op_format import RELIABILITY_LABELS, written_line
from anima_merger.cli_ready_command import UNUSUAL_NAME_NOTE, ready_path
from anima_merger.core.compat_fix_request import INPUT_SIDE, CompatFixRequest
from anima_merger.core.compat_fix_types import FixCounts, LoraFixReport, LoraFixResult
from anima_merger.core.lora_merge_prepare import PreparedMerge, PreparedMergeLora
from anima_merger.core.safety_types import Reliability

_KEPT = "keep (the type the LoRA to fix is stored in)"
_KEEP_OPTION = "--keep-source-blocks"
_FIX_OPTION = "--fix-source-blocks"
_COPIED_REASONS = (
    ("copied_only_fixed", "not in the reference"),
    ("copied_text_encoder", "text encoder"),
    ("copied_outside_blocks", "outside the blocks chosen"),
    ("copied_no_update", "no update in one of the two LoRAs"),
    ("copied_amount_zero", "the amount is 0"),
)


def _generation(item: PreparedMergeLora, target: int, option: str) -> str:
    return generation_text(item, target).replace("--source-blocks", option)


def _lora_line(label: str, item: PreparedMergeLora, target: int, option: str) -> str:
    name = safe_text(item.entry.header.path.name)
    return f"  {label}: {name}, {_generation(item, target, option)}, ranks {lora_ranks(item)}"


def _amount_text(amount: float) -> str:
    if amount == 1.0:
        return "1 (all of the common part)"
    if amount == 0.0:
        return "0 (nothing is removed)"
    return f"{amount:g} (a share of the common part)"


def _side_text(side: str) -> str:
    matrices = "down" if side == INPUT_SIDE else "up"
    return f"{side} (only the {matrices} matrices change)"


def _blocks_text(request: CompatFixRequest) -> str:
    if request.blocks is None:
        return "every block"
    shown = ", ".join(str(block) for block in sorted(request.blocks))
    return f"{shown} (the other blocks are copied as they are)"


def understood_lines(request: CompatFixRequest, prepared: PreparedMerge, dest: Path) -> list[str]:
    """What the command understood: both LoRAs, the options and the destination."""
    reference, fixed = prepared.loras
    target = prepared.target_blocks
    precision = _KEPT if request.precision is None else request.precision.value
    return [
        f"Conflict fix: {safe_text(request.fix.path.name)} against "
        f"{safe_text(request.reference.path.name)} ({target} blocks)",
        _lora_line("Reference (kept as it is)", reference, target, _KEEP_OPTION),
        _lora_line("LoRA to fix (written again as a new file)", fixed, target, _FIX_OPTION),
        f"  Side: {_side_text(request.side)}",
        f"  Amount: {_amount_text(request.amount)}",
        f"  Directions: {request.directions}",
        f"  Blocks: {_blocks_text(request)}",
        f"  Precision: {precision}",
        f"  Metadata: {request.metadata.value}",
        f"  Hash of the sources: {'yes' if request.hash_sources else 'no (--no-hash)'}",
        f"  Output: {safe_text(str(dest))}",
    ]


def _count_lines(counts: FixCounts, side: str) -> list[str]:
    matrices = "down" if side == INPUT_SIDE else "up"
    lines = [
        f"Modules of the LoRA to fix: {counts.total} in all",
        f"  corrected (the {matrices} matrix was changed): {counts.corrected}",
    ]
    for field, reason in _COPIED_REASONS:
        count: int = getattr(counts, field)
        if count:
            lines.append(f"  copied, {reason}: {count}")
    if counts.left_out_problem:
        lines.append(
            f"  left out because of a problem (copied as they are): {counts.left_out_problem}"
        )
    return lines


def report_lines(report: LoraFixReport) -> list[str]:
    """The report of a fix, measured: the table, the counts, the findings, the problems and the
    note on what is certain."""
    certain = RELIABILITY_LABELS[Reliability.CERTAIN]
    sections = [
        [f"Result of the fix (the measures are {certain}: computed on the weights)"],
        table_lines(report),
        _count_lines(report.counts, report.side),
        findings_section(report.findings),
        module_problem_lines(report.problems),
        [f"Reliability: {safe_text(report.reliability_note)}."],
    ]
    return [
        line
        for number, section in enumerate(s for s in sections if s)
        for line in ([""] if number else []) + section
    ]


def next_step_lines(reference: Path, written: Path) -> list[str]:
    """What to do with the new LoRA: measure the pair again and try an image. A file name that
    `safe_text` would change gets a note instead of the ready command."""
    certain = RELIABILITY_LABELS[Reliability.CERTAIN]
    names = (ready_path(reference), ready_path(written))
    if names[0] is None or names[1] is None:
        head = [
            f"Next: measure the pair again with 'anima-merger compat' (the numbers are {certain}); "
            f"{UNUSUAL_NAME_NOTE}"
        ]
    else:
        head = [
            f"Next: measure the pair again (the numbers are {certain}):",
            f"  anima-merger compat --lora {names[0]} --lora {names[1]}",
        ]
    return [
        *head,
        "and generate a test image with both LoRAs: that the images improve is "
        f"{RELIABILITY_LABELS[Reliability.TO_VERIFY]}.",
    ]


def result_lines(result: LoraFixResult, size: int | None, reference: Path) -> list[str]:
    """The end of a fix: the report, the file, where the recipe is and what to do next."""
    return [
        *report_lines(result.report),
        "",
        written_line(result.path, size),
        "The recipe is saved inside the file: see it with 'anima-merger recipe FILE'.",
        *next_step_lines(reference, result.path),
    ]


def check_summary(warnings: int, *, json_written: bool) -> str:
    """The last line of `--check`."""
    found = f"{warnings} warning{'' if warnings == 1 else 's'}"
    tail = " (the JSON was written)" if json_written else ""
    return f"Check passed: {found}. No LoRA was created{tail}."
