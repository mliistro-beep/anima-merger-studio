"""Merge checkpoints: `check_merge` says what is wrong, `merge_checkpoints` writes the result.

Both take a `MergeRequest` (see `core.merge_request`). The pure parts are in `merge_plan.py` (what
happens to each tensor), `merge_tensors.py` (the tensors, one at a time), `merge_scan.py` (the
first pass of the cosine methods), `merge_recipe.py` and `core.recipe`.

`check_merge` reads headers only and creates no file. It joins the safety checks that fit a merge:
`check_checkpoints` (shapes, generations, the same file twice, connector, Turbo; it includes
`check_distinct_files`), `check_merge_weights` and `check_output_complete` on the planned keys,
plus a warning for unfinished files (`*.partial`) left by an earlier run beside the destination.
When the checkpoints cannot be combined (an error), the rest is not planned: the errors say why.

`merge_checkpoints` raises the errors of the report before anything is created, then checks the
destination, hashes the sources (unless the request says no), runs the first pass of a cosine
method, and writes the output once, to a `*.partial` file renamed when the job is complete. The
warnings of the report, of the precision (fp8) and of the way the new blocks were filled are
returned in the result. The metadata of the output is the recipe alone: a merge is a new model, so
the metadata of A (training notes, hashes of A's data, a title) is not copied; ComfyUI detects
Anima from the keys, not from the metadata.

The recipe is built and validated before any hashing (a source name it cannot store is recorded
in an escaped form, with a warning), and the hashes are filled in afterwards. The identity of
each source (device, inode, size, modification time) is taken before the hashes and checked again
when the last tensor has been written, before the file is published: a source that changed raises
FileChanged and nothing is published. That is a check of file identity and time, not a re-hash.
With the hashes turned off it still runs.

Progress is in bytes over hashes (per chunk), first pass and writing together; `cancel` is asked
in every part. All sources are protected from being the destination.
"""

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.atomic_file import (
    SafeWriteError,
    check_destination,
    check_folder_writable,
    check_not_protected,
    leftover_partials,
)
from anima_merger.core.hashing import hash_files
from anima_merger.core.io_tensor_data import WEIGHT_DTYPES
from anima_merger.core.io_write import SUFFIX, write_safetensors
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.merge_plan import MergePlan, build_plan, load_models
from anima_merger.core.merge_progress import MergeProgress
from anima_merger.core.merge_recipe import merge_recipe, name_findings
from anima_merger.core.merge_request import MergeRequest, MergeResult, MergeStats
from anima_merger.core.merge_scan import first_pass, scan_bytes, scan_steps
from anima_merger.core.merge_snapshot import take_stamps
from anima_merger.core.merge_tensors import MergeCounts, merged_tensors
from anima_merger.core.messages import count_phrase, message
from anima_merger.core.precision import LossTally, Precision, precision_warnings
from anima_merger.core.recipe import Recipe
from anima_merger.core.remap_merge_map import NEW_BLOCKS_LABELS
from anima_merger.core.safety import (
    Code,
    LoadedCheckpoint,
    SafetyReport,
    check_checkpoints,
    check_merge_weights,
    check_output_complete,
)
from anima_merger.core.safety_types import Finding, error, warning

__all__ = ["check_merge", "check_merge_destination", "merge_checkpoints"]


def _leftovers(dest: str | Path | None) -> tuple[Finding, ...]:
    """A warning when an earlier interrupted run left `*.partial` files beside the destination."""
    if dest is None:
        return ()
    target = Path(os.path.abspath(dest))
    found = leftover_partials(target)
    if not found:
        return ()
    return (
        warning(
            Code.LEFTOVER_PARTIALS,
            message(
                target,
                "an earlier run that did not finish left "
                + count_phrase("unfinished file", "unfinished files", [path.name for path in found])
                + " beside the destination; they were not touched and only take disk space",
                "Delete them if no other merge is running to this folder",
            ),
        ),
    )


def check_merge_destination(request: MergeRequest, dest: str | Path) -> Path:
    """The absolute path of `dest` if the merge may be written there, else SafeWriteError.

    The destination must not be one of the sources, must be a new `.safetensors` file in an
    existing folder (models are never overwritten), and the folder must look writable. The
    writable test is an early warning only (see `check_folder_writable`): the real write stays
    authoritative. Nothing is created.
    """
    destination = Path(os.path.abspath(dest))
    # Sources first: "it is one of the input files" is the useful answer for a source
    check_not_protected(destination, [header.path for header in request.inputs])
    check_destination(destination, overwrite=False, suffix=SUFFIX)
    check_folder_writable(destination)
    return destination


def _destination_findings(request: MergeRequest, dest: str | Path | None) -> tuple[Finding, ...]:
    if dest is None:
        return ()
    try:
        check_merge_destination(request, dest)
    except SafeWriteError as problem:
        return (error(Code.DESTINATION_REFUSED, str(problem)),)
    return ()


def _around(
    request: MergeRequest, dest: str | Path | None, *, destination: bool = False
) -> SafetyReport:
    """The findings that do not need the plan: the weights, the destination (when asked) and
    the unfinished files."""
    return SafetyReport.combine(
        check_merge_weights(request.weights),
        SafetyReport(_destination_findings(request, dest) if destination else ()),
        SafetyReport(_leftovers(dest)),
    )


def _structural(request: MergeRequest) -> tuple[tuple[LoadedCheckpoint, ...], SafetyReport]:
    models = load_models(request)
    return models, check_checkpoints(models)


@dataclass(frozen=True, eq=False)
class _Prepared:
    """What a merge needs before it starts: the plan, the recipe without hashes, the report."""

    plan: MergePlan
    recipe: Recipe
    report: SafetyReport


def _planned(
    request: MergeRequest,
    models: tuple[LoadedCheckpoint, ...],
    structural: SafetyReport,
    dest: str | Path | None,
    *,
    destination: bool = False,
) -> _Prepared:
    plan = build_plan(request, models)
    recipe = merge_recipe(request, plan)  # validated now, before any hashing
    complete = check_output_complete(models[0].model.profile, models[0].model, plan.canonical_keys)
    report = SafetyReport.combine(
        structural,
        complete,
        SafetyReport(name_findings(plan)),
        _around(request, dest, destination=destination),
    )
    return _Prepared(plan, recipe, report)


def check_merge(request: MergeRequest, dest: str | Path | None = None) -> SafetyReport:
    """The findings of every safety check that fits this merge; no file is created.

    `dest` is optional: with it, unfinished files beside it are reported too. The recipe is
    built and validated too (InvalidRecipe when it cannot be), and a source whose name the recipe
    must record in an escaped form is a warning. Raises the errors of recognizing the inputs
    (ScaledFp8File, a LoRA is LoraNotCheckpoint, BlockCountMismatch for weights of another
    generation, StoredDtypeNotSupported), not findings.
    """
    models, structural = _structural(request)
    if structural.has_errors:
        return SafetyReport.combine(structural, _around(request, dest, destination=True))
    return _planned(request, models, structural, dest, destination=True).report


def _warning_precision(plan: MergePlan, request: MergeRequest) -> Precision | None:
    """The precision whose loss warning applies: the one asked for, or fp8 when A is stored so."""
    if request.precision is not None:
        return request.precision
    stored_fp8 = any(
        s.action == "blend" and s.out_dtype == Precision.FP8.dtype_name for s in plan.steps
    )
    return Precision.FP8 if stored_fp8 else None


def _new_block_warnings(plan: MergePlan, request: MergeRequest) -> tuple[str, ...]:
    first = plan.models[0].model.block_count
    smaller = any(m.model.block_count < first for m in plan.models[1:])
    if request.new_blocks == "from_source" and smaller:
        return (NEW_BLOCKS_LABELS["from_source"],)
    return ()


def _copied_warnings(plan: MergePlan, request: MergeRequest) -> tuple[str, ...]:
    """With a precision, how many copied float tensors keep another stored type, and why."""
    precision = request.precision
    if precision is None:
        return ()
    types = sorted(
        {
            step.info.dtype
            for step in plan.steps
            if step.action == "copied"
            and step.info.dtype in WEIGHT_DTYPES
            and step.info.dtype != precision.dtype_name
        }
    )
    count = sum(1 for step in plan.steps if step.action == "copied" and step.info.dtype in types)
    if not count:
        return ()
    verb = "tensor keeps its" if count == 1 else "tensors keep their"
    return (
        f"{count} {verb} stored type ({', '.join(types)}) and not {precision.value}: they are "
        "buffers (such as pos_embedder) and the Semantic Connector, which a merge copies from "
        "model A as they are (the connector is never changed), so the file is not entirely in "
        f"{precision.value}. Nothing is wrong: this is how the merge always treats them",
    )


def merge_checkpoints(
    request: MergeRequest,
    dest: str | Path,
    *,
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> MergeResult:
    """Merge the checkpoints of `request` into the new file `dest`; see the module text.

    Raises, before anything is created: the errors of `check_merge`, SafetyCheckFailed for the
    errors of the report, and SafeWriteError for a destination that exists, is not a
    `.safetensors` name or is one of the sources or of `protected`. While running: the errors of
    the reader (TensorReadError for NaN or infinity, FileChanged), of the methods
    (NonFiniteResult), of the precision (PrecisionOverflow) and of the writer; `Cancelled` when
    `cancel()` says so. Nothing is left behind on failure.
    """
    models, structural = _structural(request)
    structural.raise_if_errors()
    prepared = _planned(request, models, structural, dest)
    prepared.report.raise_if_errors()
    plan = prepared.plan
    sources = [loaded.header.path for loaded in plan.models]
    guard = [*protected, *sources]
    check_not_protected(Path(os.path.abspath(dest)), guard)  # the caller's own protected files
    destination = check_merge_destination(request, dest)
    stamps = take_stamps(sources)
    steps = scan_steps(plan, request.method)
    sizes = {loaded.header.path: loaded.header.file_size for loaded in plan.models}
    to_hash = list(sizes) if request.hash_sources else []
    meter = MergeProgress(
        progress, tuple(sizes[path] for path in to_hash), scan_bytes(steps), plan.data_bytes
    )
    hashes = None
    if to_hash:
        hashes = hash_files(
            to_hash, cancel=cancel, byte_progress=meter.hashed, expected_sizes=sizes
        )
    recipe = prepared.recipe
    if hashes is not None:
        recipe = recipe.with_hashes([hashes[loaded.header.path] for loaded in plan.models])
    similarities, span = first_pass(plan, steps, meter, cancel)
    counts, tally = MergeCounts(), LossTally()
    written = write_safetensors(
        destination,
        plan.planned,
        merged_tensors(plan, request.method, similarities, span, counts, tally, stamps),
        metadata=recipe.to_metadata(),
        protected=guard,
        progress=meter.written,
        cancel=cancel,
    )
    return _result(request, plan, prepared.report, written, recipe, counts, tally)


def _result(
    request: MergeRequest,
    plan: MergePlan,
    report: SafetyReport,
    written: Path,
    recipe: Recipe,
    counts: MergeCounts,
    tally: LossTally,
) -> MergeResult:
    """The warnings (report, precision, new blocks), the recipe and the counts of a finished run."""
    warnings = [finding.message for finding in report.warnings]
    effective = _warning_precision(plan, request)
    if effective is not None:
        warnings += precision_warnings(effective, tally)
    warnings += _copied_warnings(plan, request)
    warnings += _new_block_warnings(plan, request)
    stats = MergeStats(
        blended=counts.blended,
        copied=counts.copied,
        kept_weight_zero=counts.kept_weight_zero,
        kept_unmatched=counts.kept_unmatched,
        reencoded=counts.reencoded,
    )
    return MergeResult(written, tuple(warnings), recipe, stats)
