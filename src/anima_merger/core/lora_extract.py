"""Extract a LoRA from the difference of two checkpoints: `check_lora_extract` says what is
wrong, `extract_lora` writes it.

Both take a `LoraExtractRequest` (see `core.lora_extract_request`). The pure parts are in
`lora_extract_plan.py` (recognize the checkpoints, which modules and what ranks),
`lora_extract_factors.py` (the math of one module), `lora_extract_tensors.py` (the two passes over
the weights), `lora_extract_check.py` (the findings), `lora_extract_recipe.py` and
`lora_extract_result.py`.

The output holds, for every module of the groups chosen whose weight differs between the base A
and the tuned checkpoint B, factors with `up @ down` close to `B - A`: the best approximation of
that rank (Eckart-Young), found exactly for small modules and with a randomized SVD for the large
ones (`core.lora_extract_factors` says how close). Added to A with the bake, it gives back B at
full rank. Nothing is clamped to a quantile and no threshold drops a small difference: a weight
that is exactly the same in both is the only one left out, and is counted. The scale of every
module is 1 (alpha equal to the rank in kohya, none in PEFT).

`check_lora_extract` reads headers and creates no file. With `scan` it also reads the weights
(the first pass) and so knows which modules are identical, the ranks a dynamic rule gives, the
exact size and, for a dynamic rule only, the energy (a fixed rank measures it while writing);
without it the size is the largest the plan can give.

`extract_lora` raises the errors of the report before anything is created (the same file given as
base and tuned is one of them), checks the destination, hashes both checkpoints (unless the
request says no), makes the first pass and writes the output once, to a `*.partial` file renamed
when the job is complete. The first pass reads both weights of every module and finds those that
are identical (they are left out and counted). With a fixed rank that is all it does: the ranks
are known, the recipe in the header states no energy, and the energy is measured while the file
is written and reported in the result. With a dynamic rule (`sv_ratio`, `sv_fro`) the first pass
also decomposes every module to pick its rank and measure the energy, the recipe states it, and
the writing decomposes again and checks that each module gives the same energy. The identity of
both checkpoints is taken before the hashes and checked again when the last tensor has been
written, before the file is published: a checkpoint that changed raises FileChanged and nothing is
published. Progress is in bytes over hashes, the first pass and writing together; `cancel` is
asked in all three. Both checkpoints are protected from being the destination.
"""

import os
from collections.abc import Iterable
from pathlib import Path

from anima_merger.core.atomic_file import check_not_protected
from anima_merger.core.hashing import hash_files
from anima_merger.core.io_write import planned_file_bytes, write_safetensors
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_extract_check import extract_report
from anima_merger.core.lora_extract_plan import (
    ExtractPlan,
    build_extract_plan,
    prepare_extract,
)
from anima_merger.core.lora_extract_recipe import extract_metadata, extract_recipe
from anima_merger.core.lora_extract_request import LoraExtractRequest
from anima_merger.core.lora_extract_result import (
    ExtractCheck,
    ExtractedModule,
    ExtractSummary,
    LoraExtractResult,
    energy_share,
    extract_energy_findings,
    extracted_modules,
    identical_findings,
    summarize_extract,
)
from anima_merger.core.lora_extract_tensors import ExtractRun, extracted_tensors, measure_modules
from anima_merger.core.merge_progress import MergeProgress
from anima_merger.core.merge_snapshot import take_stamps
from anima_merger.core.output_destination import check_output_destination
from anima_merger.core.precision import precision_findings
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
from anima_merger.core.safety_types import Finding, SafetyReport

__all__ = [
    "ExtractCheck",
    "ExtractSummary",
    "ExtractedModule",
    "LoraExtractRecipe",
    "LoraExtractRequest",
    "LoraExtractResult",
    "check_lora_extract",
    "extract_lora",
]

_SAMPLE_HASH = "0" * 64
_SAMPLE_ENERGY = 0.123456  # the energy is written rounded to 6 digits


def _estimated_bytes(
    request: LoraExtractRequest,
    plan: ExtractPlan,
    recipe: LoraExtractRecipe,
    dest: str | Path | None,
) -> int:
    """The size of the output file: tensor data, header and metadata. The recipe is measured
    with the hashes and (for a dynamic rule) the energy a real run will add to it, so the
    estimate is not short."""
    final = recipe.with_energy(_SAMPLE_ENERGY) if plan.rule.is_dynamic else recipe
    if request.hash_sources:
        final = final.with_hashes([_SAMPLE_HASH, _SAMPLE_HASH])
    metadata = extract_metadata(final.to_json(), plan.modules)
    return planned_file_bytes(plan.planned, metadata, None if dest is None else Path(dest))


def check_lora_extract(
    request: LoraExtractRequest,
    dest: str | Path | None = None,
    *,
    scan: bool = False,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> ExtractCheck:
    """The findings of every safety check that fits this extraction, and the size of the output;
    no file is created.

    `dest` is optional: with it, the destination is checked and unfinished files beside it are
    reported. The recipe is built and validated too (InvalidRecipe). With `scan` the weights are
    read (the first pass: `progress` counts the bytes read, `cancel` is asked before each module)
    and the result has the identical modules, the ranks, the energy and the exact size; without
    it the plan is the largest possible one (every module, each at the rank its cap allows).
    Raises the errors of recognizing the inputs (ScaledFp8File, LoraNotCheckpoint,
    ExtractGenerationsDiffer, ExtractShapesDiffer), of planning (UnsupportedWeightType) and,
    with `scan`, NothingToExtract: they are not findings.
    """
    prepared = prepare_extract(request)
    plan = build_extract_plan(request, prepared)
    recipe = extract_recipe(request, plan)
    report = extract_report(prepared, plan, dest, destination=True)
    measures = None
    scanned = False
    if scan and not report.has_errors:  # an error stops the check before any weight is read
        meter = MergeProgress(progress, (), plan.read_bytes, 0)
        found = measure_modules(plan, on_bytes=meter.scanned, cancel=cancel)
        plan = plan.with_measures(found)
        scanned = True
        measures = [m for m in found if not m.identical] if plan.rule.is_dynamic else None
        if plan.rule.is_dynamic:
            recipe = recipe.with_energy(energy_share(found))
    size = _estimated_bytes(request, plan, recipe, dest)
    modules = extracted_modules(plan, measures)
    summary = summarize_extract(modules, plan, size)
    findings = _findings(report, summary, plan, None)
    return ExtractCheck(
        report, summary, modules, size, recipe, prepared.base.model.block_count, scanned, findings
    )


def _findings(
    report: SafetyReport, summary: ExtractSummary, plan: ExtractPlan, run: ExtractRun | None
) -> tuple[Finding, ...]:
    found = list(report.warnings)
    found += identical_findings(summary)
    if run is not None:
        found += precision_findings(plan.precision, run.tally)
    found += extract_energy_findings(summary, plan.rule)
    return tuple(found)


def extract_lora(
    request: LoraExtractRequest,
    dest: str | Path,
    *,
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> LoraExtractResult:
    """Extract the LoRA of `request` into the new file `dest`.

    Raises, before anything is created: the errors of `check_lora_extract`, SafetyCheckFailed for
    the errors of the report, and SafeWriteError for a destination that exists, is not a
    `.safetensors` name or is one of the checkpoints or of `protected`. While running: the errors
    of the reader (TensorReadError for NaN or infinity, FileChanged), InvalidDeltaValue (a
    difference too large for float32), NothingToExtract (no module differs), PrecisionOverflow
    and the errors of the writer; `Cancelled` when `cancel()` says so. Nothing is left behind on
    failure.
    """
    prepared = prepare_extract(request)
    plan = build_extract_plan(request, prepared)
    recipe = extract_recipe(request, plan)  # validated now, before any hashing
    report = extract_report(prepared, plan, dest, destination=False)
    report.raise_if_errors()
    paths = list(dict.fromkeys(plan.paths))
    guard = [*protected, *paths]
    check_not_protected(Path(os.path.abspath(dest)), guard)  # the caller's own protected files
    destination = check_output_destination(paths, dest)
    stamps = take_stamps(paths)
    sizes = {
        loaded.header.path: loaded.header.file_size for loaded in (prepared.base, prepared.tuned)
    }
    to_hash = paths if request.hash_sources else []
    meter = MergeProgress(
        progress, tuple(sizes[p] for p in to_hash), plan.read_bytes, plan.data_bytes
    )
    if to_hash:
        hashes = hash_files(
            to_hash, cancel=cancel, byte_progress=meter.hashed, expected_sizes=sizes
        )
        recipe = recipe.with_hashes([hashes[p] for p in plan.paths])
    found = measure_modules(plan, on_bytes=meter.scanned, cancel=cancel)
    plan = plan.with_measures(found)  # NothingToExtract when no module differs
    dynamic = plan.rule.is_dynamic
    if dynamic:  # a fixed rank has no energy before the write: the recipe states none
        recipe = recipe.with_energy(energy_share(found))
    run = ExtractRun()
    written = write_safetensors(
        destination,
        plan.planned,
        extracted_tensors(
            plan,
            run,
            destination,
            stamps,
            [m for m in found if not m.identical] if dynamic else None,
        ),
        metadata=extract_metadata(recipe.to_json(), plan.modules),
        protected=guard,
        progress=meter.written,
        cancel=cancel,
    )
    modules = extracted_modules(plan, run.measures)
    summary = summarize_extract(modules, plan, written.stat().st_size)
    return LoraExtractResult(
        written, _findings(report, summary, plan, run), recipe, summary, modules
    )
