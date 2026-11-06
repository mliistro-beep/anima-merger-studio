"""The plan of a bake, made from headers alone: what happens to each tensor of the checkpoint.

The tensors come in the order of the checkpoint's data and are named `output prefix + canonical
key`. A tensor is *changed* when at least one LoRA module has an effective weight other than 0
for it: it is read as float32, gets the sum of the updates and is encoded in the output type.
The contributions whose weight is 0 are dropped here (their factors are never read) and counted,
as are those the block weights say to copy (`None`). Every other tensor is *copied*: its stored
bytes when the output type is its stored type, else re-encoded. With a precision, every float
tensor is re-encoded except the buffers and opaque groups that a merge never blends either
(`BlockWeights.weight_for` is None for them): those keep their stored type.

A changed tensor needs a type the precision module can write, so with no precision chosen a
checkpoint stored in F64 or F8_E5M2 is refused (`StoredDtypeNotSupported`). No tensor data is
read.
"""

import math
from dataclasses import dataclass
from typing import Final

from anima_merger.core.arch import add_prefix
from anima_merger.core.io import DTYPE_SIZES, TensorInfo, short_text
from anima_merger.core.io_tensor_data import WEIGHT_DTYPES
from anima_merger.core.io_write import PlannedTensor
from anima_merger.core.lora_apply_prepare import Prepared
from anima_merger.core.lora_apply_request import BakeRequest
from anima_merger.core.lora_delta_errors import InvalidDeltaValue, LoraGenerationMismatch
from anima_merger.core.lora_delta_index import LoraContribution, LoraDeltaIndex, build_delta_index
from anima_merger.core.lora_format import LoraModule
from anima_merger.core.merge_errors import StoredDtypeNotSupported
from anima_merger.core.messages import message
from anima_merger.core.precision import Precision
from anima_merger.core.weights import BlockWeights

_FLOAT32_MAX: Final = 3.4028234663852886e38
_WRITABLE: Final = {precision.dtype_name: precision for precision in Precision}


@dataclass(frozen=True)
class BakeUpdate:
    """One module update of a tensor: dW += factor * (up @ down), factor = weight * alpha / rank."""

    source_index: int
    module: LoraModule
    factor: float


@dataclass(frozen=True)
class BakeStep:
    """What happens to one tensor of the checkpoint; see the module text."""

    out_name: str
    source_key: str
    info: TensorInfo
    out_dtype: str
    updates: tuple[BakeUpdate, ...]  # empty: the tensor is copied
    skipped_weight_zero: int
    skipped_copy_weights: int

    @property
    def changed(self) -> bool:
        return bool(self.updates)

    @property
    def encoded(self) -> bool:
        """True when the output type is not the stored type."""
        return self.out_dtype != self.info.dtype


@dataclass(frozen=True, eq=False)
class BakePlan:
    """The recognized inputs, the index and the steps, in the order of the checkpoint's data."""

    prepared: Prepared
    index: LoraDeltaIndex
    steps: tuple[BakeStep, ...]
    prefix: str

    @property
    def planned(self) -> tuple[PlannedTensor, ...]:
        return tuple(
            PlannedTensor(step.out_name, step.out_dtype, step.info.shape) for step in self.steps
        )

    @property
    def data_bytes(self) -> int:
        """The bytes of tensor data the output will hold."""
        return sum(DTYPE_SIZES[step.out_dtype] * math.prod(step.info.shape) for step in self.steps)

    @property
    def canonical_keys(self) -> tuple[str, ...]:
        keys = self.prepared.checkpoint.model.keys
        return tuple(keys[step.source_key].canonical for step in self.steps)


def build_bake_plan(request: BakeRequest, prepared: Prepared) -> BakePlan:
    """The steps of the bake. `prepared` must hold a source for every LoRA (`Prepared.sources`).

    Raises the errors of the index (LoraTargetMismatch, LoraGenerationMismatch...) and
    StoredDtypeNotSupported.
    """
    sources = prepared.sources
    if sources is None:
        raise LoraGenerationMismatch(
            "a LoRA made for more blocks than the checkpoint cannot be baked. Use a LoRA made "
            "for the generation of the checkpoint or a smaller one"
        )
    loaded = prepared.checkpoint
    model = loaded.model
    index = build_delta_index(loaded.header, model, sources)
    prefix = model.prefix if request.output_prefix is None else request.output_prefix
    infos = sorted(loaded.header.tensors.values(), key=lambda info: info.data_offsets)
    steps = tuple(
        _step(request, prepared, index, info, add_prefix(model.keys[info.name].canonical, prefix))
        for info in infos
    )
    return BakePlan(prepared, index, steps, prefix)


def _updates(
    contributions: tuple[LoraContribution, ...],
) -> tuple[tuple[BakeUpdate, ...], int, int]:
    """The updates to apply, and how many contributions had weight 0 and weights to copy."""
    updates: list[BakeUpdate] = []
    zero = copied = 0
    for item in contributions:
        if item.weight is None:
            copied += 1
        elif item.weight == 0.0:
            zero += 1
        else:
            factor = item.weight * item.module.scale
            if abs(factor) > _FLOAT32_MAX:
                raise InvalidDeltaValue(
                    f"the weight {item.weight} times the scale {item.module.scale} of the "
                    f"module {item.module.target.module!r} does not fit float32 (beyond "
                    "3.4e38). Use a smaller strength or smaller block weights"
                )
            updates.append(BakeUpdate(item.source_index, item.module, factor))
    return tuple(updates), zero, copied


def _step(
    request: BakeRequest,
    prepared: Prepared,
    index: LoraDeltaIndex,
    info: TensorInfo,
    out_name: str,
) -> BakeStep:
    model = prepared.checkpoint.model
    updates, zero, copied = _updates(index.by_key.get(info.name, ()))
    precision = request.precision
    if info.dtype not in WEIGHT_DTYPES:
        out_dtype = info.dtype
    elif updates:
        out_dtype = info.dtype if precision is None else precision.dtype_name
        if out_dtype not in _WRITABLE:
            raise StoredDtypeNotSupported(
                message(
                    prepared.checkpoint.header.path,
                    f"tensor {short_text(info.name)} is stored as {info.dtype}, a type this "
                    "bake cannot write back",
                    "Choose a precision (fp32, bf16 or fp16) so the result is written in it",
                )
            )
    else:
        blended = BlockWeights(model.profile).weight_for(model.keys[info.name]) is not None
        out_dtype = precision.dtype_name if precision is not None and blended else info.dtype
    return BakeStep(out_name, info.name, info, out_dtype, updates, zero, copied)
