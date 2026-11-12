"""The `anima-merger lora-merge` command: merge several LoRAs into one new LoRA.

Imported by `cli` only when the command is used: the merge needs torch.

Order of the run: read the headers and recognize the LoRAs (this fixes the generation the merge
ends in), read the block weights against that generation, print what was understood, run the
checks and print what they found, check the disk space, then merge. A finding that is an error
stops the run with exit code 1; warnings are printed with their reliability label and the work
goes on. The core writes to a `*.partial` file renamed when the job is complete, so a failure or
Ctrl+C leaves nothing, and the sources are never overwritten.
"""

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_OK,
    clear_progress,
    print_error,
    print_lines,
)
from anima_merger.cli_lora_groups import GROUPS_DEST, LoraGroup
from anima_merger.cli_lora_merge_format import (
    check_summary,
    lora_module_total,
    result_lines,
    understood_lines,
)
from anima_merger.cli_merge_format import finding_text
from anima_merger.cli_merge_usage import DEFAULT_GLOBAL_WEIGHT
from anima_merger.cli_op_format import space_line, warning_lines
from anima_merger.cli_parsers import KEEP_PRECISION
from anima_merger.cli_rank_options import rank_rule_for
from anima_merger.cli_run import byte_progress, failure_text, free_space, guarded, size_of
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import read_header
from anima_merger.core.lora_merge import check_lora_merge, merge_loras
from anima_merger.core.lora_merge_errors import FormatCannotHoldTextEncoder
from anima_merger.core.lora_merge_prepare import PreparedMerge, PreparedMergeLora, prepare_merge
from anima_merger.core.lora_merge_request import (
    LoraMergeRequest,
    MergeEntry,
    MergeMode,
    MetadataMode,
)
from anima_merger.core.lora_merge_result import MergeCheck
from anima_merger.core.precision import Precision
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_text import parse_weights

DEFAULT_STRENGTH = 1.0
_DISK_FULL = "not enough free disk space"
_PEFT_TEXT_ENCODER = (
    "the PEFT format has no text encoder part, and the merged LoRA would have one (modules "
    "whose keys start with lora_te_). Add --no-te to leave that part out, or use --format "
    "kohya (the default), which can hold it"
)


class LoraMergeInputError(AnimaMergerError):
    """One of the LoRAs of the command line could not be read or understood."""


def _entry(number: int, group: LoraGroup) -> MergeEntry:
    """The entry of a group, without weights yet; a failure names the position and file."""
    try:
        strength = DEFAULT_STRENGTH if group.strength is None else group.strength
        return MergeEntry(read_header(group.path), strength, None, group.source_blocks)
    except (AnimaMergerError, OSError) as exc:
        raise LoraMergeInputError(
            f"LoRA {number} ({group.path.name}): {failure_text(exc)}"
        ) from exc


def _deciding_lora(prepared: PreparedMerge) -> str:
    """`LoRA N (name)` of the first LoRA made for the generation the merge ends in (the target
    is the largest generation among the LoRAs, so there always is one)."""
    number, item = next(
        (n, item)
        for n, item in enumerate(prepared.loras, start=1)
        if item.made_for == prepared.target_blocks
    )
    return f"LoRA {number} ({item.entry.header.path.name})"


def _fits_own_generation(text: str, item: PreparedMergeLora) -> bool:
    """True when the weights text is valid for the generation the LoRA was made for."""
    try:
        parse_weights(build_profile(GENERATIONS[item.made_for]), text)
    except WeightsError:
        return False
    return True


def _weighted(
    number: int, item_entry: MergeEntry, group: LoraGroup, prepared: PreparedMerge
) -> MergeEntry:
    """The entry with its block weights, read for the generation the merge ends in.

    When the text is wrong only because the merge ends in a larger generation than the one of
    this LoRA (it would fit the LoRA's own), the error says which LoRA decided the generation;
    any other mistake is told plainly.
    """
    text = DEFAULT_GLOBAL_WEIGHT if group.weights is None else group.weights
    try:
        weights = parse_weights(prepared.profile, text)
    except WeightsError as exc:
        problem = f"LoRA {number} ({group.path.name}): {exc}"
        if _fits_own_generation(text, prepared.loras[number - 1]):
            target = prepared.target_blocks
            problem = (
                f"{problem.rstrip('.')}. The merge ends in {target} blocks because of "
                f"{_deciding_lora(prepared)}, so the weights must be written for {target} blocks"
            )
        raise LoraMergeInputError(problem) from exc
    return replace(item_entry, weights=weights)


def _request(args: argparse.Namespace) -> tuple[LoraMergeRequest, PreparedMerge]:
    """The request with the block weights read for the generation the merge ends in, and the
    LoRAs recognized for that request."""
    groups: tuple[LoraGroup, ...] = getattr(args, GROUPS_DEST)
    entries = tuple(_entry(n, group) for n, group in enumerate(groups, start=1))
    request = LoraMergeRequest(
        entries,
        mode=MergeMode(args.mode),
        rank_rule=None if args.rank is None else rank_rule_for(args, args.rank),
        include_text_encoder=not args.no_te,
        metadata=MetadataMode(args.metadata),
        file_format=args.format,
        precision=None if args.precision == KEEP_PRECISION else Precision(args.precision),
        hash_sources=not args.no_hash,
    )
    first = prepare_merge(request)  # headers only: this tells the target generation
    weighted = request.with_entries(
        tuple(
            _weighted(n, entry, group, first)
            for n, (entry, group) in enumerate(zip(entries, groups, strict=True), start=1)
        )
    )
    return weighted, prepare_merge(weighted)


def _check(request: LoraMergeRequest, dest: Path) -> MergeCheck:
    try:
        return check_lora_merge(request, dest)
    except FormatCannotHoldTextEncoder as exc:
        raise LoraMergeInputError(_PEFT_TEXT_ENCODER) from exc


def _report_findings(check: MergeCheck) -> None:
    """Warnings on the output, errors on the error stream, each with its reliability label."""
    print_lines(f"warning: {finding_text(f)}" for f in check.report.warnings)
    for finding in check.report.errors:
        print_error(finding_text(finding))


def _space(needed: int, dest: Path, *, exact: bool) -> tuple[str, list[str]]:
    """The disk space line and the errors (the folder of the output must exist)."""
    _, free = free_space(dest.parent)
    line = space_line("merged LoRA", needed, free, dest.parent, exact=exact)
    if free >= needed:
        return line, []
    return line, [
        f"{_DISK_FULL} in {dest.parent} for the merged LoRA. Free some space or choose another "
        "folder"
    ]


def _merge_job(request: LoraMergeRequest, dest: Path, check: MergeCheck, total: int) -> None:
    try:
        result = merge_loras(
            request, dest, protected=[], progress=byte_progress(sys.stderr, "merge")
        )
    finally:
        clear_progress(sys.stderr)
    already_shown = {finding.message for finding in check.report.warnings}
    late = [w for w in result.warnings if w not in already_shown]
    print_lines(warning_lines(late))
    warned = bool(check.report.warnings or late)
    print_lines(
        result_lines(
            result,
            size_of(result.path),
            total,
            warned=warned,
            dynamic_rank=request.rank_rule is not None,
        )
    )


def _stop(check: bool, errors: int, warnings: int) -> int:
    """End the run on errors: the `--check` summary, or the sentence that nothing was started."""
    if check:
        print_lines([check_summary(errors, warnings)])
    else:
        print_error(
            "the LoRA merge was not started because of the errors above. Nothing was created"
        )
    return EXIT_BAD_INPUT if errors else EXIT_OK


def _lora_merge(args: argparse.Namespace) -> int:
    request, prepared = _request(args)
    dest = Path(os.path.abspath(args.out))
    print_lines(understood_lines(request, prepared, dest))
    check = _check(request, dest)
    _report_findings(check)
    warnings = len(check.report.warnings)
    if check.report.has_errors:
        return _stop(args.check, len(check.report.errors), warnings)
    line, problems = _space(check.estimated_bytes, dest, exact=request.rank_rule is None)
    print_lines([line])
    for problem in problems:
        print_error(problem)
    if args.check or problems:
        return _stop(args.check, len(problems), warnings)
    _merge_job(request, dest, check, lora_module_total(request, prepared))
    return EXIT_OK


def run_lora_merge(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _lora_merge(args), cancelled="LoRA merge cancelled.")
