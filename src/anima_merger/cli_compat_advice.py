"""Suggestions, findings, module problems and the closing reminder of `compat`."""

from anima_merger.cli_format import safe_text
from anima_merger.cli_op_format import RELIABILITY_LABELS, finding_text
from anima_merger.core.compat_types import CompatReport, Suggestion
from anima_merger.core.safety_types import Reliability

MAX_PROBLEMS_SHOWN = 10


def _fragment(report: CompatReport, suggestion: Suggestion) -> list[str]:
    """Two lines: which LoRA the option is for, then the option alone, ready to use; none when
    the suggestion has no option."""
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


def suggestion_lines(report: CompatReport) -> list[str]:
    """The suggestions, each with its reliability label and, when it has one, the option to use."""
    if not report.suggestions:
        return ["Suggestions: none (the measures give nothing to fix)"]
    lines = [
        "Suggestions (the sums are measured on the weights; that a change fixes the images is "
        "to try with a test image):"
    ]
    for number, suggestion in enumerate(report.suggestions, start=1):
        label = RELIABILITY_LABELS[suggestion.reliability]
        lines.append(f"  {number}. [{label}] {safe_text(suggestion.text)}")
        lines += _fragment(report, suggestion)
    return lines


def finding_lines(report: CompatReport) -> list[str]:
    """The findings of the check, each with its reliability label."""
    if not report.findings:
        return ["Findings: none"]
    return [
        f"Findings ({len(report.findings)}):",
        *(f"  - {finding.level.value}: {finding_text(finding)}" for finding in report.findings),
    ]


def problem_lines(report: CompatReport) -> list[str]:
    """The modules that could not be measured (a damaged file, numbers too large)."""
    if not report.problems:
        return []
    shown = report.problems[:MAX_PROBLEMS_SHOWN]
    lines = [
        f"Modules that could not be measured ({len(report.problems)}): they are left out of the "
        "sums; the file may be damaged"
    ]
    for problem in shown:
        owner = "base checkpoint " if problem.lora < 0 else ""
        lines.append(
            f"  - {owner}{safe_text(problem.name)}: {safe_text(problem.module)}: "
            f"{safe_text(problem.problem)}"
        )
    if len(report.problems) > len(shown):
        lines.append(f"  ... and {len(report.problems) - len(shown)} more (see --json)")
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
