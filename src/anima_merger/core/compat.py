"""Compatibility of 2 to 8 LoRAs, from their weights alone (F6): `check_compatibility`.

The question is "what happens when these LoRAs are used together?", answered without generating
an image, for a merge and also for LoRAs only combined at generation time (ComfyUI, Krita). The
LoRAs are recognized and put on one generation like `lora-merge` does (`prepare_merge`: the
largest generation wins, smaller LoRAs are moved in memory with the manifests of `remap`), with
their strengths and block weights. The measures, per pair and per module, aggregated per block,
per component and in total:

- cosine of the updates: do they push the same weights the same way (add up twice) or opposite
  ways (cancel)? Negative strengths flip the sign;
- overlap of the output directions: do they use the same directions of the weights (one dominates)?
  Reported with the chance level;
- total strength: the norm of the sum over the strongest single LoRA, and, with a base checkpoint,
  over the weights it changes;
- prompt reading: the share of each LoRA in cross_attn k and v, the pair measures there, and
  trigger words that coincide;
- adaLN: the share of each LoRA in the modules that set the global look (a hypothesis);
- text encoder modules: the same measures on their own line.

Cost: a module of a very high rank (up to 4096) takes seconds to measure (two QRs of tall
matrices and an SVD of the core) and cannot be interrupted inside: `cancel` is asked between
modules only, so a cancel waits for the module being measured.

Everything is computed on the small factors (r x r matrices, see `core.compat_measures`); the
out x in matrices are never built. With a base, one checkpoint tensor is read at a time. The
traffic light and the words are in `core.compat_verdict`; the numbers are certain, what they mean
for the images is to verify on Anima. Problems in the files (NaN, numbers too large) are results
(`CompatReport.problems`, a finding). Raised: the errors of recognizing the LoRAs (as in the LoRA
merge), `BaseCheckpointMismatch`, `Cancelled`, `FileChanged` (a source changed while measuring)
and the errors of reading a file.
"""

from anima_merger.core.compat_base import check_base
from anima_merger.core.compat_plan import build_tasks
from anima_merger.core.compat_report import build_report
from anima_merger.core.compat_request import CompatRequest
from anima_merger.core.compat_run import measure_all
from anima_merger.core.compat_types import CompatReport
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_merge_prepare import prepare_merge
from anima_merger.core.merge_snapshot import take_stamps, verify_stamps

__all__ = ["check_compatibility"]


def check_compatibility(
    request: CompatRequest, *, progress: ProgressFn | None = None, cancel: CancelFn | None = None
) -> CompatReport:
    """The compatibility report of the LoRAs of `request` (see the module text).

    `progress(done, total)` counts bytes of factors (and of base tensors) read; `cancel()` is
    asked before each module.
    """
    prepared = prepare_merge(request.merge_request())
    tasks = build_tasks(prepared)
    base = None
    if request.base is not None:
        base = (request.base, check_base(request.base, prepared, tasks))
    paths = [e.header.path for e in request.loras]
    stamps = take_stamps([*paths, *([request.base.path] if request.base is not None else [])])
    measured = measure_all(prepared, tasks, base, progress=progress, cancel=cancel)
    verify_stamps(stamps)
    return build_report(request, prepared, measured.modules, measured.problems)
