"""Fix the conflict between two LoRAs: `check_compat_fix` computes it, `run_compat_fix` writes it.

The question is "what does the LoRA to fix keep once what it has in common with the reference is
removed?". The reference stays as it is; the other LoRA is written again as a new LoRA, with a
projection (NP-LoRA, arXiv 2511.11051) applied on one SIDE of each module (`core.compat_fix_math`):
on the output side (the default) the update `dW_fix` becomes `(I - t * U U^T) @ dW_fix`, with `U`
the strongest output directions of the update of the reference and `t` the amount, and only the
`up` matrix changes; on the input side (as in the paper) it becomes `dW_fix @ (I - t * V V^T)`
with `V` the strongest input directions, and only `down` changes. The other matrix, alpha, rank,
shapes and key names of every module are those of the LoRA to fix. With amount 1 and every
direction the cosine of the pair becomes 0 on either side (the part that points the same way is
gone). The overlap of the output directions that `compat` reports goes to about 0 in the modules
corrected on the output side with the full amount and every direction (the written columns are
orthogonal to the output directions of the reference); with less it usually goes down, and on the
input side it can go either way: the report says which, and says to measure again.
The two LoRAs must be of one generation: there is no remap here.

Both entry points take a `CompatFixRequest` (`core.compat_fix_request`) and give the same
`LoraFixReport` (`core.compat_fix_types`): the pair before and after, in total and per block and
component, measured with the code of the compatibility check (`core.compat_measures`) with the
two LoRAs at strength 1 and no block weights; "after" is measured on what is written, after the
cast to the output precision. The report also holds the share of the LoRA to fix that remains,
the modules corrected, copied and left out for a problem, the findings and a note on what is
certain (the numbers) and what is to verify on Anima (that the images improve).

`estimate_compat_fix_bytes` gives the exact size of the file from the headers alone (a real run
uses it for its disk space line, so it stays one pass: it never calls the check).

`check_compat_fix` reads the factors only (cheap), computes everything and writes nothing. It does
not hash the files, so it never finds two files with the same content: `FixSameFile` for that is
raised by `run_compat_fix` only, and not at all with `hash_sources=False` (then the fix of a file
against its own copy runs, and the report says little remains).
`run_compat_fix` raises the errors of the check and of the destination before anything is created,
hashes the sources (unless the request says no, for the recipe in the header), writes the output
once to a `*.partial` file renamed when the job is complete, and verifies that the sources did not
change (FileChanged). Progress is in bytes (hashes, then factors read). `cancel` is asked
between modules (`Cancelled`, nothing is left behind). Peak memory is about one module.

Raised: the errors of recognizing the LoRAs (`LoraNotMergeable`, `LoraFormatError`s,
`InvalidSourceGeneration`), `FixGenerationsDiffer`, `FixBlocksOutOfRange`, `LoraSizesDiffer`,
`FixRankTooLarge` (before anything is read), `NothingToCorrect`, `UnsupportedStoredType`,
`MetadataTooLarge`, `SafeWriteError` for a destination that exists, is not a `.safetensors` name
or is a source or in `protected`, `FixSameFile` (for the same file, by identity, in both entry
points; for two files with the same content only in `run_compat_fix`, found by the hashes, and
never with `hash_sources=False`), `FixResultDamaged` (NaN, infinity or numbers that do not fit the
precision in what the fix would write or copy), `FixMathFailed` and `FixOutOfMemory` (the computer
failed on a module: any of its work, see `core.compat_fix_guard`), the errors of the reader (every
one but "not finite", which is a problem of the module, stops the job) and the writer,
`Cancelled`, `FileChanged`.
"""

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.atomic_file import check_not_protected
from anima_merger.core.compat_fix_errors import FixSameFile
from anima_merger.core.compat_fix_plan import FixPlan, build_fix_plan
from anima_merger.core.compat_fix_recipe import fix_recipe
from anima_merger.core.compat_fix_report import build_fix_report
from anima_merger.core.compat_fix_request import CompatFixRequest
from anima_merger.core.compat_fix_state import FixRun
from anima_merger.core.compat_fix_tensors import fixed_tensors
from anima_merger.core.compat_fix_types import LoraFixCheck, LoraFixResult
from anima_merger.core.hashing import hash_files
from anima_merger.core.io_write import planned_file_bytes, write_safetensors
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_merge_metadata import MetadataResult, SourceMetadata, build_metadata
from anima_merger.core.lora_merge_prepare import PreparedMerge, prepare_merge
from anima_merger.core.lora_merge_request import MetadataMode
from anima_merger.core.merge_progress import MergeProgress
from anima_merger.core.merge_snapshot import take_stamps
from anima_merger.core.messages import message
from anima_merger.core.output_destination import check_output_destination
from anima_merger.core.recipe_lora_fix import LoraFixRecipe

__all__ = [
    "LoraFixCheck",
    "LoraFixResult",
    "check_compat_fix",
    "estimate_compat_fix_bytes",
    "run_compat_fix",
]

_SAMPLE_HASHES = ["0" * 64, "1" * 64]  # as long as real ones (the recipe wants two different)


@dataclass(frozen=True, eq=False)
class _Job:
    """A fix that passed every check: what the run needs to hash, measure and write."""

    request: CompatFixRequest
    prepared: PreparedMerge
    plan: FixPlan
    recipe: LoraFixRecipe
    metadata: MetadataResult  # built once, with the recipe as it was before the hashes


def _metadata(request: CompatFixRequest, prepared: PreparedMerge, recipe: str) -> MetadataResult:
    reference, fixed = (item.entry.header for item in prepared.loras)
    sources = [SourceMetadata(fixed.path, fixed.metadata)]
    if request.metadata is MetadataMode.ALL:
        sources.append(SourceMetadata(reference.path, reference.metadata))
    return build_metadata(request.metadata, sources, recipe, rank=None)


def _prepare(request: CompatFixRequest) -> _Job:
    prepared = prepare_merge(request.merge_request())
    plan = build_fix_plan(request, prepared)
    recipe = fix_recipe(request, prepared)
    return _Job(request, prepared, plan, recipe, _metadata(request, prepared, recipe.to_json()))


def check_compat_fix(
    request: CompatFixRequest,
    dest: str | Path | None = None,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> LoraFixCheck:
    """What the fix would do and the size of the file; none is created.

    `dest` is optional: with it the destination is checked (SafeWriteError). The factors are
    read and everything is computed: `progress` counts the bytes read and `cancel` is asked
    before each module. The files are not hashed, so two different files with the same content are
    not found here (`FixSameFile` comes from `run_compat_fix`): the report of such a pair says that
    little remains. Raises the errors listed in the module text."""
    job = _prepare(request)
    paths = job.plan.paths
    if dest is not None:
        check_output_destination(paths, dest)
    shown = Path(os.path.abspath(dest)) if dest is not None else Path("output.safetensors")
    meter = MergeProgress(progress, (), job.plan.read_bytes, 0)
    run = FixRun()
    stamps = take_stamps(paths)
    for _ in fixed_tensors(
        job.plan, request, run, shown, stamps, cancel=cancel, on_bytes=meter.scanned
    ):
        pass  # drained, never written: the dry run
    report = build_fix_report(request, job.plan, run, job.metadata.warnings)
    return LoraFixCheck(report, job.recipe, _estimated_bytes(job, request, shown if dest else None))


def estimate_compat_fix_bytes(request: CompatFixRequest, dest: str | Path | None = None) -> int:
    """The size of the file `run_compat_fix` writes, from the headers alone: no factor is read and
    no file is hashed, so it costs about as much as reading two headers. It is EXACT: the plan
    gives the type and shape of every tensor written (the output precision, or the type of the
    first module for all of them with `precision=None`; alphas keep their own type), the metadata
    is built as the run builds it, and the recipe is as long as the real one (a hash is 64
    characters whether or not it is known yet). `dest` only names the file in an error."""
    shown = None if dest is None else Path(os.path.abspath(dest))
    return _estimated_bytes(_prepare(request), request, shown)


def _same_content(path: Path) -> FixSameFile:
    return FixSameFile(
        message(
            path,
            "the reference and the LoRA to fix are different files with the same content, so "
            "there is nothing to remove",
            "Choose two different LoRAs",
        )
    )


def _estimated_bytes(job: _Job, request: CompatFixRequest, dest: Path | None) -> int:
    """The size of the output: tensor data, header and metadata, with the recipe as long as the
    real one will be (the hashes are 64 characters)."""
    final = job.recipe
    if request.hash_sources:
        final = final.with_hashes(_SAMPLE_HASHES)
    sized = job.metadata.with_recipe(final.to_json())
    return planned_file_bytes(job.plan.planned, sized.metadata, dest)


def run_compat_fix(
    request: CompatFixRequest,
    dest: str | Path,
    *,
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> LoraFixResult:
    """Write the fixed LoRA to the new file `dest`; see the module text for what is raised.

    Two files with the same content are refused (`FixSameFile`) only when the sources are hashed:
    with `hash_sources=False` there is no hash to compare and the fix runs."""
    job = _prepare(request)
    paths = list(job.plan.paths)
    guard = [*protected, *paths]
    check_not_protected(Path(os.path.abspath(dest)), guard)  # the caller's own protected files
    destination = check_output_destination(paths, dest)
    stamps = take_stamps(paths)
    sizes = {item.entry.header.path: item.entry.header.file_size for item in job.prepared.loras}
    to_hash = paths if request.hash_sources else []
    meter = MergeProgress(progress, tuple(sizes[p] for p in to_hash), job.plan.read_bytes, 0)
    recipe = job.recipe
    if to_hash:
        hashes = hash_files(
            to_hash, cancel=cancel, byte_progress=meter.hashed, expected_sizes=sizes
        )
        digests = [hashes[p] for p in paths]
        if digests[0] == digests[1]:
            raise _same_content(paths[1])
        recipe = recipe.with_hashes(digests)
    run = FixRun()
    written = write_safetensors(
        destination,
        job.plan.planned,
        fixed_tensors(
            job.plan, request, run, destination, stamps, cancel=cancel, on_bytes=meter.scanned
        ),
        metadata=job.metadata.with_recipe(recipe.to_json()).metadata,
        protected=guard,
        cancel=cancel,
    )
    report = build_fix_report(request, job.plan, run, job.metadata.warnings)
    return LoraFixResult(report, recipe, Path(written), Path(written).stat().st_size)
