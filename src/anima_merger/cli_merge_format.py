"""The text of the `merge` command: what was understood, what was found, what was made.

Plain strings only (no printing, no I/O). The echo exists to catch a misread value before the
work starts, so it shows every resolved value in the form the user can type back.
"""

from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.cli_op_format import RELIABILITY_OF_METHOD, written_line
from anima_merger.core.merge_request import MergeRequest, MergeResult
from anima_merger.core.methods_registry import method_info
from anima_merger.core.safety_types import Finding, Reliability
from anima_merger.core.weights_text import format_weights


def _role_label(method: str, index: int) -> str:
    letter = chr(ord("A") + index)
    roles = method_info(method).roles
    role = roles[min(index, len(roles) - 1)]
    return letter if role == letter else f"{letter} ({role})"


RELIABILITY_LABELS = {
    Reliability.CERTAIN: "certo",
    Reliability.PROBABLE: "probabile",
    Reliability.TO_VERIFY: "da verificare su Anima",
}


def finding_text(finding: Finding) -> str:
    """The message of a finding with its reliability label, safe to show."""
    return f"{safe_text(finding.message)} (reliability: {RELIABILITY_LABELS[finding.reliability]})"


def check_summary(errors: int, warnings: int) -> str:
    """The last line of `--check`."""
    found = f"{errors} error{'' if errors == 1 else 's'} and {warnings} warning" + (
        "" if warnings == 1 else "s"
    )
    if errors:
        return f"Check failed: {found}. The merge would not start. Nothing was created."
    return f"Check passed: {found}. Nothing was created."


def understood_lines(request: MergeRequest, dest: Path, prefix_a: str) -> list[str]:
    """What the command understood: method, models by role, weights, output, precision, prefix."""
    precision = "keep (each tensor keeps the type stored in A)"
    if request.precision is not None:
        precision = request.precision.value
    prefix = f"{request.output_prefix}"
    if request.output_prefix is None:
        prefix = f"kept from A ({prefix_a})"
    lines = [f"Merge: {request.method}"]
    lines += [
        f"  {_role_label(request.method, index)}: {safe_text(str(header.path.name))}"
        for index, header in enumerate(request.inputs)
    ]
    lines += [
        f"  Weights: {safe_text(format_weights(request.weights))}",
        f"  Output: {safe_text(str(dest))}",
        f"  Precision: {precision}",
        f"  Output prefix: {prefix}",
        f"  New blocks: {request.new_blocks}",
    ]
    if request.seed is not None:
        lines.append(f"  Seed: {request.seed}")
    return lines


def result_lines(
    result: MergeResult, request: MergeRequest, size: int | None, *, warned: bool
) -> list[str]:
    """The end of a merge: the file, the counts, the recipe and how far the method is known."""
    stats = result.stats
    info = method_info(request.method)
    lines = [
        written_line(result.path, size),
        f"Tensors: {stats.blended} blended, {stats.copied} copied as they are, "
        f"{stats.kept_weight_zero + stats.kept_unmatched} kept from A "
        f"({stats.kept_weight_zero} with weight 0, {stats.kept_unmatched} with no match in the "
        "other models).",
        "The recipe is saved inside the file: see it with 'anima-merger recipe FILE'.",
        f"{RELIABILITY_OF_METHOD}: {info.reliability}",
    ]
    if warned:
        lines.append("See the warnings above for what is unverified.")
    return lines
