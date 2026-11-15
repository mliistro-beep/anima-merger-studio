"""The merged DiT weights, made while the model loads, one tensor at a time.

sd-scripts reads the DiT with `MemoryEfficientSafeOpen(path)` (`library/lora_utils.py`): it asks
for the keys, then for each tensor in that order. `MergedTensorFile` has that interface and makes
each tensor with the merge of the core (`core.merge_tensors.merged_tensors`, float32 math,
written as bf16) when it is asked for, so memory holds the model once and about one tensor more:
the merged file is never written. LoRAs are then applied by sd-scripts on top of these tensors, as
on a file.

The sources are checked as `merge` checks them (`check_merge`, errors stop), their identity
(device, inode, size, time) is taken before the first tensor and verified when the model has been
read: a source that changed raises FileChanged from the end of the `with` block, before the model
is used. Progress counts bytes (the first pass of the cosine methods, then the tensors) and is
reported through `progress(done, total)`.
"""

import math
import warnings
from collections import deque
from collections.abc import Generator
from types import TracebackType
from typing import TYPE_CHECKING, Self

import torch

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import DTYPE_SIZES
from anima_merger.core.jobs import ProgressFn
from anima_merger.core.merge_ckpt import check_merge
from anima_merger.core.merge_plan import MergePlan, build_plan, load_models
from anima_merger.core.merge_progress import MergeProgress
from anima_merger.core.merge_scan import first_pass, scan_bytes, scan_steps
from anima_merger.core.merge_snapshot import FileStamp, take_stamps
from anima_merger.core.merge_tensors import MergeCounts, merged_tensors
from anima_merger.core.methods import CosineRange
from anima_merger.core.precision import LossTally
from anima_merger.preview.merge_build import build_merge_request
from anima_merger.preview.merge_job import MergeJob

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

# safetensors dtype name -> torch dtype, for every type a checkpoint can hold
_TORCH_DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


class MergeSourceError(AnimaMergerError):
    """The merge cannot serve the model; the message says what to do."""


def tensor_from_buffer(
    buffer: "ReadableBuffer", dtype: str, shape: tuple[int, ...]
) -> torch.Tensor:
    """A new tensor of `shape` made of the bytes of `buffer` (little-endian, row-major); it owns
    its memory, so nothing writes into the buffer of the merge."""
    kind = _TORCH_DTYPES.get(dtype)
    if kind is None:
        raise MergeSourceError(
            f"a tensor is stored as {dtype}, a type the merge cannot give to the model. Use "
            "checkpoints stored as float tensors"
        )
    data = bytearray(memoryview(buffer).cast("B"))
    if not data:
        return torch.empty(shape, dtype=kind)
    with warnings.catch_warnings():  # a bytearray is writable: no warning, kept for old torch
        warnings.simplefilter("ignore", UserWarning)
        return torch.frombuffer(data, dtype=kind).reshape(shape)


class MergedTensorFile:
    """Stands in for sd-scripts' `MemoryEfficientSafeOpen` on the file of model A: the same
    `keys`, `metadata`, `get_tensor(key, device, dtype)` and `with`, served from the merge."""

    def __init__(
        self,
        plan: MergePlan,
        tensors: Generator[tuple[str, "ReadableBuffer"]],
        meter: MergeProgress,
    ) -> None:
        self._steps = plan.steps
        self._tensors = tensors
        self._meter = meter
        self._total = plan.data_bytes
        self._next = 0
        self._done_bytes = 0

    def keys(self) -> list[str]:
        return [step.out_name for step in self._steps]

    def metadata(self) -> dict[str, str]:
        return {}

    def get_tensor(
        self,
        key: str,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """The next tensor of the model; sd-scripts asks for them in the order of `keys`."""
        if self._next >= len(self._steps) or self._steps[self._next].out_name != key:
            raise MergeSourceError(
                f"the model asked for the tensor {key!r} out of order, and the merge can give "
                "them only in the order of the file. This is a bug of the app, or sd-scripts "
                "changed: run 'anima-merger setup --check' and report it"
            )
        step = self._steps[self._next]
        name, buffer = next(self._tensors)
        self._next += 1
        tensor = tensor_from_buffer(buffer, step.out_dtype, step.info.shape)
        self._done_bytes += DTYPE_SIZES[step.out_dtype] * math.prod(step.info.shape)
        self._meter.written(self._done_bytes, self._total)
        return tensor.to(device=device, dtype=dtype)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Close the merge. When the model was read without an error, the last step is asking
        the generator for one more tensor: it checks the sources (FileChanged)."""
        if error is not None:
            self._close()
            return
        if self._next < len(self._steps):
            self._close()
            raise MergeSourceError(
                f"the model read {self._next} of its {len(self._steps)} tensors: not all of "
                "them, so it would be incomplete. This is a bug of the app, or sd-scripts "
                "changed: run 'anima-merger setup --check' and report it"
            )
        deque(self._tensors, maxlen=0)  # ends at once, after verifying the sources

    def _close(self) -> None:
        self._tensors.close()


def open_merged(job: MergeJob, progress: ProgressFn | None) -> MergedTensorFile:
    """Check the merge of `job` with the checks of `merge`, run the first pass of a cosine
    method, and give the file that serves the tensors. The errors of the core go on
    (SafetyCheckFailed, FileChanged, the errors of the files and of the weights)."""
    model, request = build_merge_request(job)
    if model.block_count != job.blocks:
        raise MergeSourceError(
            f"model A has {model.block_count} blocks, and the merge was prepared for {job.blocks} "
            "blocks: the file changed since the command started. Run the command again"
        )
    check_merge(request).raise_if_errors()
    plan = build_plan(request, load_models(request))
    stamps: tuple[FileStamp, ...] = take_stamps(loaded.header.path for loaded in plan.models)
    steps = scan_steps(plan, request.method)
    meter = MergeProgress(progress, (), scan_bytes(steps), plan.data_bytes)
    similarities, span = first_pass(plan, steps, meter, None)
    tensors = _tensors(plan, request.method, similarities, span, stamps)
    return MergedTensorFile(plan, tensors, meter)


def _tensors(
    plan: MergePlan,
    method: str,
    similarities: dict[str, float],
    span: CosineRange | None,
    stamps: tuple[FileStamp, ...],
) -> Generator[tuple[str, "ReadableBuffer"]]:
    return merged_tensors(plan, method, similarities, span, MergeCounts(), LossTally(), stamps)
