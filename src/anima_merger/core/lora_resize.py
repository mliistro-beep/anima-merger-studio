"""Resize a LoRA: reduce its rank, module by module, by the SVD of each module's update.

`check_lora_resize` says what a resize would do and `resize_lora` writes the file. Both take a
`LoraResizeRequest` (see `core.lora_resize_request`) and are a thin layer over the LoRA merge
(`core.lora_merge`): the LoRA is merged alone, with strength 1 and neutral block weights, in the
`svd` mode with the rank rule. Everything the merge guarantees holds here: the update `up @ down`
of every module is replaced by its best approximation of the rank the rule gives (Eckart-Young:
nothing of that rank is closer), the factors are never built larger than one module at a time,
the output is written to a `*.partial` file renamed when the job is complete, the source is never
changed and is checked once more before the file is published.

The rank of a module never goes above its own: asking for a rank higher than a module has is not
an error, the module keeps its rank and loses nothing, and one note says how many modules were
in that case (only when the rank asked for is above their own). A module with no update
(largest singular value at or under 1e-6) gets rank 1 with a dynamic rule, as in the
sd-scripts; a fixed rank looks at no value. The rank of a module (and so
the size of the file) follows from its weights with a dynamic rule, so the sizes and the energy
are exact only after a first pass over the factors, which `check_lora_resize` makes with `scan`
(the default) and `resize_lora` always makes before it writes.

The numbers (ranks before and after, energy kept, sizes, the weakest modules) are in
`core.lora_resize_result`; they are measured, so they are certain. Which rule and parameter give
good images on Anima is to verify.
"""

from collections.abc import Iterable
from pathlib import Path

from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_merge import check_lora_merge, merge_loras
from anima_merger.core.lora_merge_result import RESIZE_PURPOSE
from anima_merger.core.lora_resize_request import LoraResizeRequest
from anima_merger.core.lora_resize_result import (
    LoraResizeCheck,
    LoraResizeResult,
    ResizeModule,
    ResizeSummary,
    check_findings,
    resize_modules,
    small_modules_findings,
    summarize_resize,
)

__all__ = [
    "LoraResizeCheck",
    "LoraResizeRequest",
    "LoraResizeResult",
    "ResizeModule",
    "ResizeSummary",
    "check_lora_resize",
    "resize_lora",
]


def check_lora_resize(
    request: LoraResizeRequest,
    dest: str | Path | None = None,
    *,
    scan: bool = True,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> LoraResizeCheck:
    """What a resize would do, and the size of the file; none is created.

    With `scan` the factors are read (a first pass: `progress` counts the bytes read, `cancel` is
    asked before each module) and the ranks, the size and the energy are exact. Without it, a
    fixed rank still gives the exact ranks and size, and a dynamic rule the largest ones it can
    give, with no energy. Raises the errors of `check_lora_merge`.
    """
    check = check_lora_merge(
        request.as_merge_request(),
        dest,
        scan=scan,
        purpose=RESIZE_PURPOSE,
        progress=progress,
        cancel=cancel,
    )
    modules = resize_modules(check.ranks, check.energy)
    summary = summarize_resize(
        modules,
        rule=request.rule,
        size_before=request.header.file_size,
        size_after=check.estimated_bytes,
        energy=check.energy,
        stats=check.stats,
    )
    return LoraResizeCheck(
        check.report,
        summary,
        modules,
        check.estimated_bytes,
        check.recipe,
        check.target_blocks,
        check.energy is not None,
        check_findings(summary, check.energy, request.rule),
    )


def resize_lora(
    request: LoraResizeRequest,
    dest: str | Path,
    *,
    protected: Iterable[Path],
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> LoraResizeResult:
    """Write the resized LoRA to the new file `dest`.

    Raises what `merge_loras` raises, before anything is created (the errors of the check, a
    report with errors, a destination that exists, is not a `.safetensors` name or is the source
    or in `protected`) and while running (the errors of the reader and the writer, `Cancelled`,
    RankChangedBetweenPasses). Nothing is left behind on failure.
    """
    done = merge_loras(
        request.as_merge_request(),
        dest,
        protected=protected,
        purpose=RESIZE_PURPOSE,
        progress=progress,
        cancel=cancel,
    )
    modules = resize_modules(done.ranks, done.energy)
    summary = summarize_resize(
        modules,
        rule=request.rule,
        size_before=request.header.file_size,
        size_after=Path(done.path).stat().st_size,
        energy=done.energy,
        stats=done.stats,
    )
    findings = (*done.findings, *small_modules_findings(summary, request.rule))
    return LoraResizeResult(
        done.path, findings, done.recipe, summary, modules, done.text_encoder_unverified
    )
