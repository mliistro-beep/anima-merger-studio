"""Merge LoRAs into one LoRA: `check_lora_merge` says what is wrong, `merge_loras` writes it.

Both take a `LoraMergeRequest` (see `core.lora_merge_request`). The pure parts are in
`lora_merge_prepare.py` (recognize the files, remap a smaller LoRA in memory), `lora_merge_plan.py`
(which modules the output has, their ranks and sizes), `lora_merge_factors.py` (the math of one
module), `lora_merge_tensors.py` (the tensors, one module at a time, and the energy pass),
`lora_merge_metadata.py`, `lora_merge_recipe.py` and `core.recipe_lora_merge`.

The output holds, for every module of the target generation, `up @ down` equal to the sum over
the LoRAs of strength * block weight * (alpha / rank) * (up @ down). In the `concat` mode that is
exact: the ranks are put side by side and the output type is the only rounding. In the `svd` mode
the sum is reduced to the rank asked for (or to the rank a rank rule picks for each module, see
`core.lora_rank_rules`), and the energy kept is measured per module. The scale of
every output module is 1: its alpha is its rank (kohya) or absent (PEFT).

A LoRA made for a smaller generation than the largest of the inputs is remapped in memory, with
the same manifests as the `remap` command, and the result is the same as merging the file
`remap` writes (the mapping is certain; how well such a LoRA works on the larger model is to
verify). The generation is the largest of the inputs, so no LoRA is ever too large.

`check_lora_merge` reads headers (and the alpha scalars) and creates no file; with `scan` it also
reads the factors of an svd merge and does the first pass, so that it reports the energy and, with
a dynamic rank rule, the ranks and the size the rule gives (else those are the largest possible).
`merge_loras` raises
the errors of the report before anything is created, checks the destination, hashes the sources
(unless the request says no), measures the energy in the svd mode (a first pass over the factors,
because the recipe in the header states it) and writes the output once, to a `*.partial` file
renamed when the job is complete. The identity of every source is taken before the hashes and
checked again when the last tensor has been written, before the file is published: a source that
changed raises FileChanged and nothing is published. Progress is in bytes over hashes, the energy
pass and writing together; `cancel` is asked in all three. With a dynamic rank rule the first pass
also picks the ranks, the header is made from them, and the write pass checks that it picks the
same ones. All sources are protected from being
the destination.
"""

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.atomic_file import check_not_protected
from anima_merger.core.hashing import hash_files
from anima_merger.core.io_write import planned_file_bytes, write_safetensors
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_merge_check import merge_lora_findings, name_findings
from anima_merger.core.lora_merge_metadata import MetadataResult, SourceMetadata, build_metadata
from anima_merger.core.lora_merge_plan import MergePlan, build_merge_plan
from anima_merger.core.lora_merge_prepare import PreparedMerge, prepare_merge
from anima_merger.core.lora_merge_recipe import merge_recipe
from anima_merger.core.lora_merge_request import LoraMergeRequest, MergeEntry, MergeMode
from anima_merger.core.lora_merge_result import (
    MERGE_PURPOSE,
    LoraMergeResult,
    MergeCheck,
    MergeEnergy,
    MergePurpose,
    MergeStats,
    ModuleRanks,
    energy_warnings,
    merge_stats,
    module_ranks,
    summarize_energy,
)
from anima_merger.core.lora_merge_tensors import (
    MergeRun,
    ModuleEnergy,
    factor_bytes,
    measure_energy,
    merged_tensors,
)
from anima_merger.core.merge_progress import MergeProgress
from anima_merger.core.merge_snapshot import FileStamp, take_stamps
from anima_merger.core.output_destination import (
    check_output_destination,
    destination_findings,
    leftover_findings,
)
from anima_merger.core.precision import precision_warnings
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.core.safety_types import SafetyReport

__all__ = [
    "LoraMergeRequest",
    "LoraMergeResult",
    "MergeCheck",
    "MergeEnergy",
    "MergeEntry",
    "MergePurpose",
    "MergeStats",
    "ModuleEnergy",
    "ModuleRanks",
    "check_lora_merge",
    "merge_loras",
]


def _metadata(
    prepared: PreparedMerge, plan: MergePlan, request: LoraMergeRequest, recipe: str
) -> MetadataResult:
    ranks = {module.rank for module in plan.modules}
    sources = [
        SourceMetadata(item.entry.header.path, item.entry.header.metadata)
        for item in prepared.loras
    ]
    return build_metadata(
        request.metadata, sources, recipe, rank=next(iter(ranks)) if len(ranks) == 1 else None
    )


def check_lora_merge(
    request: LoraMergeRequest,
    dest: str | Path | None = None,
    *,
    scan: bool = False,
    purpose: MergePurpose = MERGE_PURPOSE,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> MergeCheck:
    """The findings of every safety check that fits this merge, and the size of the output; no
    file is created.

    `dest` is optional: with it, the destination is checked and unfinished files beside it are
    reported. The recipe and the metadata are built and validated too (InvalidRecipe,
    MetadataTooLarge). With `scan`, an svd merge reads the factors and does the first pass: the
    result has the energy and the ranks and size a dynamic rank rule gives; `progress` counts the
    bytes read and `cancel` is asked before each module (Cancelled). Raises the errors of
    recognizing the inputs (LoraNotMergeable, InvalidSourceGeneration, BlockCountMismatch for
    weights of another generation, the LoraFormatError subclasses), those of planning
    (LoraSizesDiffer, RankTooLarge, NothingToMerge, FormatCannotHoldTextEncoder,
    UnsupportedStoredType) and InvalidLoraFactors: they are not findings.
    """
    prepared = prepare_merge(request)
    plan = build_merge_plan(request, prepared)
    recipe = merge_recipe(request, plan, purpose.operation)
    metadata = _metadata(prepared, plan, request, recipe.to_json())  # validated before hashing
    report = _report(request, prepared, plan.paths, dest, purpose, destination=True)
    energy = None
    if scan and request.mode is MergeMode.SVD:
        meter = MergeProgress(progress, (), factor_bytes(plan), 0)
        energy, plan = _first_pass(plan, meter, cancel)
        metadata = _metadata(prepared, plan, request, recipe.to_json())
    size = _estimated_file_bytes(request, plan, recipe, metadata, dest)
    return MergeCheck(
        report, merge_stats(plan), prepared.target_blocks, size, recipe, energy, module_ranks(plan)
    )


def _first_pass(
    plan: MergePlan, meter: MergeProgress, cancel: CancelFn | None
) -> tuple[MergeEnergy, MergePlan]:
    """The energy of every module and the plan with the ranks the pass picked (the same plan
    unless the rank rule is dynamic)."""
    energy = summarize_energy(measure_energy(plan, on_bytes=meter.scanned, cancel=cancel))
    if plan.dynamic:
        plan = plan.with_ranks([item.rank for item in energy.modules])
    return energy, plan


_SAMPLE_HASH = "0" * 64
_SAMPLE_ENERGY = 0.123456  # the energy is written rounded to 6 digits


def _estimated_file_bytes(
    request: LoraMergeRequest,
    plan: MergePlan,
    recipe: LoraMergeRecipe,
    metadata: MetadataResult,
    dest: str | Path | None,
) -> int:
    """The size of the output file: tensor data, header and metadata. The recipe is measured
    with the hashes and the energy a real run will add to it, so the estimate is not short."""
    final = recipe
    if request.hash_sources:
        final = final.with_hashes([_SAMPLE_HASH] * len(request.loras))
    if request.mode is MergeMode.SVD:
        final = final.with_energy(_SAMPLE_ENERGY)
    sized = metadata.with_recipe(final.to_json())
    return planned_file_bytes(plan.planned, sized.metadata, None if dest is None else Path(dest))


def _report(
    request: LoraMergeRequest,
    prepared: PreparedMerge,
    paths: Iterable[Path],
    dest: str | Path | None,
    purpose: MergePurpose,
    *,
    destination: bool,
) -> SafetyReport:
    """All the findings; the destination is checked here only for `check_lora_merge`, a merge
    checks it itself when it is about to write."""
    return SafetyReport.combine(
        SafetyReport(merge_lora_findings(request, prepared, purpose)),
        SafetyReport(name_findings(prepared)),
        SafetyReport(destination_findings(list(paths), dest) if destination else ()),
        SafetyReport(leftover_findings(dest)),
    )


def merge_loras(
    request: LoraMergeRequest,
    dest: str | Path,
    *,
    protected: Iterable[Path],
    purpose: MergePurpose = MERGE_PURPOSE,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> LoraMergeResult:
    """Merge the LoRAs of `request` into the new LoRA file `dest`.

    Raises, before anything is created: the errors of `check_lora_merge`, SafetyCheckFailed for
    the errors of the report, and SafeWriteError for a destination that exists, is not a
    `.safetensors` name or is one of the sources or of `protected`. While running: the errors of
    the reader (TensorReadError for NaN or infinity, FileChanged), InvalidDeltaValue (a factor
    too large for float32), PrecisionOverflow and the errors of the writer; `Cancelled` when
    `cancel()` says so. Nothing is left behind on failure.
    """
    prepared = prepare_merge(request)
    plan = build_merge_plan(request, prepared)
    recipe = merge_recipe(request, plan, purpose.operation)
    metadata = _metadata(prepared, plan, request, recipe.to_json())  # checked before any work
    report = _report(request, prepared, plan.paths, dest, purpose, destination=False)
    report.raise_if_errors()
    paths = list(plan.paths)
    guard = [*protected, *paths]
    check_not_protected(Path(os.path.abspath(dest)), guard)  # the caller's own protected files
    job = _Job(
        request, prepared, plan, report, metadata, check_output_destination(paths, dest), guard
    )
    return _run(job, recipe, take_stamps(paths), purpose, progress, cancel)


@dataclass(frozen=True, eq=False)
class _Job:
    """A merge that passed every check: what `_run` needs to hash, measure and write."""

    request: LoraMergeRequest
    prepared: PreparedMerge
    plan: MergePlan
    report: SafetyReport
    metadata: MetadataResult  # built once, with the recipe as it was before hashes and energy
    destination: Path
    guard: list[Path]  # the files that may never be the destination


def _run(
    job: _Job,
    recipe: LoraMergeRecipe,
    stamps: tuple[FileStamp, ...],
    purpose: MergePurpose,
    progress: ProgressFn | None,
    cancel: CancelFn | None,
) -> LoraMergeResult:
    request, prepared, plan = job.request, job.prepared, job.plan
    sizes = {item.entry.header.path: item.entry.header.file_size for item in prepared.loras}
    svd = request.mode is MergeMode.SVD
    to_hash = list(plan.paths) if request.hash_sources else []
    meter = MergeProgress(
        progress,
        tuple(sizes[p] for p in to_hash),
        factor_bytes(plan) if svd else 0,
        plan.data_bytes,
    )
    if to_hash:
        hashes = hash_files(
            to_hash, cancel=cancel, byte_progress=meter.hashed, expected_sizes=sizes
        )
        recipe = recipe.with_hashes([hashes[item.entry.header.path] for item in prepared.loras])
    energy = None
    metadata = job.metadata
    if svd:
        energy, plan = _first_pass(plan, meter, cancel)
        recipe = recipe.with_energy(energy.share)
        if plan.dynamic:  # the ranks are known now: the header has to say so
            metadata = _metadata(prepared, plan, request, recipe.to_json())
    final = metadata.with_recipe(recipe.to_json())
    run = MergeRun()
    written = write_safetensors(
        job.destination,
        plan.planned,
        merged_tensors(plan, run, job.destination, stamps),
        metadata=final.metadata,
        protected=job.guard,
        progress=meter.written,
        cancel=cancel,
    )
    warnings = _warnings(request, plan, job.report, final, run, energy, purpose)
    return LoraMergeResult(
        written,
        warnings,
        recipe,
        merge_stats(plan),
        energy,
        plan.text_encoder_modules,
        module_ranks(plan),
    )


def _warnings(
    request: LoraMergeRequest,
    plan: MergePlan,
    report: SafetyReport,
    metadata: MetadataResult,
    run: MergeRun,
    energy: MergeEnergy | None,
    purpose: MergePurpose,
) -> tuple[str, ...]:
    found = [finding.message for finding in report.warnings]
    found += metadata.warnings
    found += precision_warnings(plan.precision, run.tally)
    if energy is not None and request.rule is not None:
        found += energy_warnings(energy, request.rule, purpose)
    return tuple(found)
