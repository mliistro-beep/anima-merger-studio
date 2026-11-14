"""Suggestions, findings, module problems and the closing reminder of `compat`."""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.cli_lora_groups import LoraGroup
from anima_merger.cli_op_format import RELIABILITY_LABELS, finding_text
from anima_merger.cli_ready_command import UNUSUAL_NAME_NOTE, ready_path
from anima_merger.core.compat_types import CompatReport, ModuleProblem, Suggestion
from anima_merger.core.safety_types import Finding, Reliability

MAX_PROBLEMS_SHOWN = 10


def _fix_command(
    report: CompatReport, suggestion: Suggestion, groups: Sequence[LoraGroup] | None
) -> list[str]:
    """The ready-to-use `compat-fix` line: the files as the user gave them (the file names when
    the groups are not known) with the `--source-blocks` given to each of the two LoRAs, quoted
    for a shell. The strengths and block weights are not part of the fix and are left out. A file
    name `safe_text` would change gets a note instead of the line."""
    shown = [LoraGroup(Path(item.name)) for item in report.loras] if groups is None else groups
    keep, fix = shown[suggestion.other], shown[suggestion.lora]
    names = (ready_path(keep.path), ready_path(fix.path))
    if names[0] is None or names[1] is None:
        return [f"     note: {UNUSUAL_NAME_NOTE}"]
    parts = ["anima-merger", "compat-fix", "--keep", names[0]]
    if keep.source_blocks is not None:
        parts += ["--keep-source-blocks", str(keep.source_blocks)]
    parts += ["--fix", names[1]]
    if fix.source_blocks is not None:
        parts += ["--fix-source-blocks", str(fix.source_blocks)]
    return [f"     ready to use: {' '.join([*parts, '--out', 'NEW.safetensors'])}"]


def _fragment(
    report: CompatReport, suggestion: Suggestion, groups: Sequence[LoraGroup] | None = None
) -> list[str]:
    """Two lines: which LoRA the option is for, then the option alone, ready to use; none when
    the suggestion has no option. A conflict fix has one line: the whole command."""
    if suggestion.kind == "fix_conflict":
        return _fix_command(report, suggestion, groups)
    if suggestion.strength is not None:
        option = f"--strength {suggestion.strength:g}"
        written_for = ""
    elif suggestion.weights_text is not None:
        option = f'--weights "{suggestion.weights_text}"'
        own = report.loras[suggestion.lora].made_for_blocks
        written_for = (
            f" (written for {report.target_blocks} blocks)" if own != report.target_blocks else ""
        )
    else:
        return []
    item = report.loras[suggestion.lora]
    return [
        f"     for LoRA {item.index + 1} ({safe_text(item.name)}), after its --lora{written_for}:",
        f"     ready to use: {safe_text(option)}",
    ]


def suggestion_lines(report: CompatReport, groups: Sequence[LoraGroup] | None = None) -> list[str]:
    """The suggestions, each with its reliability label and, when it has one, the option to use.
    `groups` are the `--lora` groups in the order of the report (their files and source blocks),
    for the `compat-fix` line."""
    if not report.suggestions:
        return ["Suggestions: none (the measures give nothing to fix)"]
    lines = [
        "Suggestions (the sums are measured on the weights; that a change fixes the images is "
        "to try with a test image):"
    ]
    for number, suggestion in enumerate(report.suggestions, start=1):
        label = RELIABILITY_LABELS[suggestion.reliability]
        lines.append(f"  {number}. [{label}] {safe_text(suggestion.text)}")
        lines += _fragment(report, suggestion, groups)
    return lines


def findings_section(findings: Sequence[Finding]) -> list[str]:
    """Findings, each with its reliability label (shared with the epoch comparison)."""
    if not findings:
        return ["Findings: none"]
    return [
        f"Findings ({len(findings)}):",
        *(f"  - {finding.level.value}: {finding_text(finding)}" for finding in findings),
    ]


def finding_lines(report: CompatReport) -> list[str]:
    """The findings of the check, each with its reliability label."""
    return findings_section(report.findings)


def problem_lines(report: CompatReport) -> list[str]:
    """The modules that could not be measured (a damaged file, numbers too large)."""
    return module_problem_lines(report.problems)


def module_problem_lines(problems: Sequence[ModuleProblem]) -> list[str]:
    """The modules that could not be measured, from the problems of a report (shared with the
    epoch comparison)."""
    if not problems:
        return []
    shown = problems[:MAX_PROBLEMS_SHOWN]
    lines = [
        f"Modules that could not be measured ({len(problems)}): they are left out of the "
        "sums; the file may be damaged"
    ]
    for problem in shown:
        owner = "base checkpoint " if problem.lora < 0 else ""
        lines.append(
            f"  - {owner}{safe_text(problem.name)}: {safe_text(problem.module)}: "
            f"{safe_text(problem.problem)}"
        )
    if len(problems) > len(shown):
        lines.append(f"  ... and {len(problems) - len(shown)} more (see --json)")
    return lines


def reminder_lines() -> list[str]:
    """What the numbers are worth: the closing words of every report."""
    return [
        "Reminder:",
        f"  The measures are {RELIABILITY_LABELS[Reliability.CERTAIN]} (they are computed on the "
        "weights); what the lights mean for the images is "
        f"{RELIABILITY_LABELS[Reliability.TO_VERIFY]}, and the thresholds are a first calibration.",
        "  A low cosine does not mean the LoRAs are of different concepts: two LoRAs of the same "
        "subject measured 0.08 (probabile).",
        "  Generate a test image with the combination before trusting it.",
    ]
