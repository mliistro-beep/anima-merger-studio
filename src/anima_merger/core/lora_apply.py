"""Bake LoRAs into a checkpoint: `check_bake` says what is wrong, `bake_loras` writes the result.

Both take a `BakeRequest` (see `core.lora_apply_request`). The checkpoint gets, tensor by tensor,
W + sum over the LoRAs of strength * block weight * (alpha / rank) * (up @ down), the formula of
ComfyUI. The pure parts are in `lora_apply_prepare.py` (recognize the files, remap a smaller LoRA
in memory), `lora_apply_plan.py` (what happens to each tensor), `lora_apply_tensors.py` (the
tensors, one at a time), `lora_apply_rounding.py`, `lora_apply_recipe.py`, `lora_delta*.py` (the
update of a module and the index of modules by checkpoint key) and `core.recipe_bake`.

Not bit-identical with ComfyUI at runtime. ComfyUI adds the update on the GPU in fp16 (fp32 on
the CPU) to the weight at load time and rounds it to the weight type with plain round-to-nearest
(stochastic rounding only exists for fp8). This bake does the math in float32 and rounds once to
the output type, so a baked model is close to what ComfyUI gives with the LoRA applied at runtime
but not the same bits; the difference is below the rounding of bf16 or fp16 (to verify on
Anima). The loss of the update to rounding is measured and reported (`lora_apply_rounding.py`).

A LoRA made for a smaller generation than the checkpoint is remapped in memory, with the same
manifests as the `remap` command, and the result is the same as baking the file `remap` writes
(the mapping is certain; how well such a LoRA works on the larger model is to verify). A LoRA
made for more blocks than the checkpoint is refused. The text encoder modules of a LoRA are not
applied (a checkpoint holds only the DiT); they are counted in the findings and in the result.

`check_bake` reads headers (and the alpha scalars of the LoRAs) and creates no file. `bake_loras`
raises the errors of the report before anything is created, checks the destination, hashes the
sources (unless the request says no) and writes the output once, to a `*.partial` file renamed
when the job is complete. The metadata of the output is the recipe alone (`core.recipe_bake`). The
identity of every source is taken before the hashes and checked again when the last tensor has
been written, before the file is published: a source that changed raises FileChanged and nothing
is published. Progress is in bytes over hashes and writing together; `cancel` is asked in both.
All sources are protected from being the destination.
"""

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.atomic_file import check_not_protected
from anima_merger.core.hashing import hash_files
from anima_merger.core.io_tensor_data import WEIGHT_DTYPES
from anima_merger.core.io_write import write_safetensors
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_apply_check import bake_lora_findings, complete_findings, name_findings
from anima_merger.core.lora_apply_errors import BakeError
from anima_merger.core.lora_apply_plan import BakePlan, build_bake_plan
from anima_merger.core.lora_apply_prepare import Prepared, prepare
from anima_merger.core.lora_apply_recipe import bake_recipe
from anima_merger.core.lora_apply_request import BakeRequest, LoraEntry
from anima_merger.core.lora_apply_result import BakeResult, BakeStats
from anima_merger.core.lora_apply_rounding import rounding_findings
from anima_merger.core.lora_apply_tensors import BakeRun, baked_tensors
from anima_merger.core.merge_progress import MergeProgress
from anima_merger.core.merge_snapshot import take_stamps
from anima_merger.core.output_destination import (
    check_output_destination,
    destination_findings,
    leftover_findings,
)
from anima_merger.core.precision import Precision, kept_type_finding, precision_findings
from anima_merger.core.recipe_bake import BakeRecipe
from anima_merger.core.safety import SafetyReport
from anima_merger.core.safety_types import Finding

__all__ = ["BakeRequest", "BakeResult", "BakeStats", "LoraEntry", "bake_loras", "check_bake"]


def _input_paths(prepared: Prepared) -> list[Path]:
    """The checkpoint and the distinct LoRA files, in order: what is hashed and protected."""
    paths = [prepared.checkpoint.header.path, *(i.entry.header.path for i in prepared.loras)]
    return list(dict.fromkeys(paths))


@dataclass(frozen=True, eq=False)
class _Ready:
    """What a bake needs before it starts: the plan, the recipe without hashes, the report."""

    plan: BakePlan | None  # None when a LoRA cannot be used (the report has the error)
    recipe: BakeRecipe | None
    report: SafetyReport


def _ready(
    request: BakeRequest,
    prepared: Prepared,
    dest: str | Path | None,
    *,
    destination: bool = False,
) -> _Ready:
    paths = _input_paths(prepared)
    around = SafetyReport.combine(
        SafetyReport(destination_findings(paths, dest) if destination else ()),
        SafetyReport(leftover_findings(dest)),
    )
    loras = SafetyReport(bake_lora_findings(prepared))
    if prepared.sources is None or loras.has_errors:
        return _Ready(None, None, SafetyReport.combine(loras, around))
    plan = build_bake_plan(request, prepared)
    recipe = bake_recipe(request, plan)  # validated now, before any hashing
    report = SafetyReport.combine(
        loras, complete_findings(plan), SafetyReport(name_findings(prepared)), around
    )
    return _Ready(plan, recipe, report)


def check_bake(request: BakeRequest, dest: str | Path | None = None) -> SafetyReport:
    """The findings of every safety check that fits this bake; no file is created.

    `dest` is optional: with it, the destination is checked and unfinished files beside it are
    reported. The recipe is built and validated too (InvalidRecipe when it cannot be). Raises the
    errors of recognizing the inputs (ScaledFp8File, a LoRA given as the checkpoint is
    LoraNotCheckpoint, LoraNotUsable for a file that is not an Anima LoRA this version can apply,
    InvalidSourceGeneration, BlockCountMismatch for weights of another generation), those of
    matching the modules to the checkpoint (LoraTargetMismatch, LoraGenerationMismatch,
    InvalidLoraFactors) and StoredDtypeNotSupported: they are not findings.
    """
    return _ready(request, prepare(request), dest, destination=True).report


def _kept_type_findings(plan: BakePlan, precision: Precision | None) -> tuple[Finding, ...]:
    """With a precision, how many float tensors keep their stored type, and why."""
    if precision is None:
        return ()
    kept = [
        step
        for step in plan.steps
        if not step.changed
        and step.info.dtype in WEIGHT_DTYPES
        and step.info.dtype != precision.dtype_name
        and not step.encoded
    ]
    if not kept:
        return ()
    return (
        kept_type_finding(
            len(kept),
            sorted({step.info.dtype for step in kept}),
            precision,
            "they are buffers (such as pos_embedder) and the Semantic Connector, which a bake "
            "never changes",
            "Nothing is wrong: this is how a merge treats them too",
        ),
    )


def _effective_precision(plan: BakePlan, precision: Precision | None) -> Precision | None:
    """The precision whose loss warning applies: the one asked for, or fp8 when stored so."""
    if precision is not None:
        return precision
    stored_fp8 = any(s.changed and s.out_dtype == Precision.FP8.dtype_name for s in plan.steps)
    return Precision.FP8 if stored_fp8 else None


_PRIORITY = (Precision.FP8, Precision.BF16, Precision.FP16, Precision.FP32)


def _output_precision(plan: BakePlan, precision: Precision | None) -> Precision:
    """The precision the changed tensors are rounded to: the one asked for, else the stored one
    (the lossiest of them when the checkpoint mixes types)."""
    if precision is not None:
        return precision
    kinds = {step.out_dtype for step in plan.steps if step.changed}
    return next((p for p in _PRIORITY if p.dtype_name in kinds), Precision.FP32)


def bake_loras(
    request: BakeRequest,
    dest: str | Path,
    *,
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> BakeResult:
    """Bake the LoRAs of `request` into the checkpoint and write the new file `dest`.

    Raises, before anything is created: the errors of `check_bake`, SafetyCheckFailed for the
    errors of the report, and SafeWriteError for a destination that exists, is not a
    `.safetensors` name or is one of the sources or of `protected`. While running: the errors of
    the reader (TensorReadError for NaN or infinity, FileChanged), InvalidDeltaValue (an update
    too large for float32), PrecisionOverflow and the errors of the writer; `Cancelled` when
    `cancel()` says so. Nothing is left behind on failure.
    """
    prepared = prepare(request)
    ready = _ready(request, prepared, dest)  # the destination is checked below, as a merge does
    ready.report.raise_if_errors()
    plan, recipe = ready.plan, ready.recipe
    if plan is None or recipe is None:  # pragma: no cover - a LoRA that cannot be used is an error
        raise BakeError(
            "the bake could not be planned and the checks found no reason. This is a bug of the "
            "app: report it with the files used"
        )
    paths = _input_paths(prepared)
    guard = [*protected, *paths]
    check_not_protected(Path(os.path.abspath(dest)), guard)  # the caller's own protected files
    destination = check_output_destination(paths, dest)
    stamps = take_stamps(paths)
    sizes = {
        item.path: item.file_size
        for item in (prepared.checkpoint.header, *(i.entry.header for i in prepared.loras))
    }
    to_hash = list(paths) if request.hash_sources else []
    meter = MergeProgress(progress, tuple(sizes[p] for p in to_hash), 0, plan.data_bytes)
    if to_hash:
        hashes = hash_files(
            to_hash, cancel=cancel, byte_progress=meter.hashed, expected_sizes=sizes
        )
        recipe = recipe.with_hashes(
            [hashes[prepared.checkpoint.header.path]]
            + [hashes[i.entry.header.path] for i in prepared.loras]
        )
    run = BakeRun()
    written = write_safetensors(
        destination,
        plan.planned,
        baked_tensors(plan, run, stamps),
        metadata=recipe.to_metadata(),
        protected=guard,
        progress=meter.written,
        cancel=cancel,
    )
    return BakeResult(
        written,
        _findings(request, plan, ready.report, run),
        recipe,
        _stats(plan, run),
        run.rounding.stats(),
        plan.index.text_encoder_left_out,
    )


def _findings(
    request: BakeRequest, plan: BakePlan, report: SafetyReport, run: BakeRun
) -> tuple[Finding, ...]:
    """The warnings (report, precision, rounding, kept types) of a finished run."""
    found = list(report.warnings)
    effective = _effective_precision(plan, request.precision)
    if effective is not None:
        found += precision_findings(effective, run.tally)
    found += rounding_findings(run.rounding.stats(), _output_precision(plan, request.precision))
    found += _kept_type_findings(plan, request.precision)
    return tuple(found)


def _stats(plan: BakePlan, run: BakeRun) -> BakeStats:
    return BakeStats(
        changed=run.counts.changed,
        copied=run.counts.copied,
        reencoded=run.counts.reencoded,
        skipped_weight_zero=sum(step.skipped_weight_zero for step in plan.steps),
        skipped_copy_weights=sum(step.skipped_copy_weights for step in plan.steps),
    )
