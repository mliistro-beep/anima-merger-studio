"""Comparison of the epochs of one LoRA, from their weights alone (F6): `compare_epochs`.

The question is "how does this LoRA change from epoch to epoch, and which epoch is worth a
preview?", answered without generating an image. The epochs (2 to 30 files of one training, with
the same strength and block weights) are put in order from the metadata and the names
(`core.compat_epochs_order`), checked to be of one training (same generation, no remapping, same
modules: `core.compat_epochs_check`) and measured on the small factors, module by module, with
the same maths as the compatibility check but without pairs and overlaps, so 30 epochs stay
cheap (`core.compat_epochs_run`). For each epoch: the norm, its growth, how much it moved from
the previous epoch, the cosines with the previous and the final one, and which strength of the
final epoch matches it; per block, the norm and the share of the energy; with a base checkpoint,
the update against the weights it changes (the base tensor of a module is read once for all the
epochs).

The numbers are certain; the signs of overcooking and the candidate epochs are judgements with
thresholds that are still to verify on Anima (`core.compat_epochs_thresholds`). Problems in the
files (NaN, numbers too large) are results (`EpochsReport.problems`, findings: one per file with
problems), unless nothing is left to measure. Raised: the
errors of the request (`InvalidEpochsRequest`), `DuplicateEpoch`, `EpochsNotComparable`, the
errors of recognizing the LoRAs (as in the LoRA merge), `BaseCheckpointMismatch`,
`NoModulesMeasured` (no module of the DiT could be measured), `Cancelled`, `FileChanged` and the
errors of reading a file. `cancel` is asked between modules only.
"""

from anima_merger.core.compat_base import check_base
from anima_merger.core.compat_epochs_check import check_same_training
from anima_merger.core.compat_epochs_meta import read_epoch_meta
from anima_merger.core.compat_epochs_order import order_epochs
from anima_merger.core.compat_epochs_prepare import prepare_epochs
from anima_merger.core.compat_epochs_report import build_epochs_report, require_dit_measured
from anima_merger.core.compat_epochs_request import EpochsRequest
from anima_merger.core.compat_epochs_run import measure_epochs
from anima_merger.core.compat_epochs_types import EpochsReport
from anima_merger.core.compat_plan import build_tasks
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.merge_snapshot import take_stamps, verify_stamps

__all__ = ["compare_epochs"]


def compare_epochs(
    request: EpochsRequest, *, progress: ProgressFn | None = None, cancel: CancelFn | None = None
) -> EpochsReport:
    """The comparison of the epochs of `request` (see the module text).

    `progress(done, total)` counts bytes of factors (and of base tensors) read; `cancel()` is
    asked before each module."""
    given = [read_epoch_meta(e.header) for e in request.epochs]
    order = order_epochs(given)
    metas = [given[i] for i in order.indexes]
    entries = tuple(request.epochs[i] for i in order.indexes)
    prepared = prepare_epochs(entries)
    findings = [*order.findings, *check_same_training(prepared, metas)]
    tasks = build_tasks(prepared)
    base = None
    if request.base is not None:
        base = (request.base, check_base(request.base, prepared, tasks))
    paths = [e.header.path for e in entries]
    stamps = take_stamps([*paths, *([request.base.path] if request.base is not None else [])])
    measured = measure_epochs(prepared, tasks, base, progress=progress, cancel=cancel)
    verify_stamps(stamps)
    require_dit_measured(tasks, measured)
    return build_epochs_report(
        metas,
        order.criterion,
        prepared.target_blocks,
        measured,
        findings,
        base_given=request.base is not None,
    )
