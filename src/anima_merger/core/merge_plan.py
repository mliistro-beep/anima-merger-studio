"""The plan of a checkpoint merge, made from headers alone: what happens to each tensor of A.

The plan follows the profile of model A. Its tensors come in the order of A's data, they are
named `output prefix + canonical key`, and each gets one action:

- `copied`: never blended (buffers such as pos_embedder, opaque groups such as the Semantic
  Connector, and tensors that are not float weights): the stored bytes of A, in A's type, always;
- `weight_zero`: the effective weight is 0: A's tensor, as stored bytes when the output type is
  A's type, encoded otherwise (the other models are not read, except by the first pass of the
  cosine methods, see merge_scan.py);
- `unmatched`: some other model has no tensor for it (a block inserted in A, with `keep_a`): A's
  tensor, as for weight 0, and counted so the user can be told;
- `blend`: read as float32, combined by the method with the effective weight, encoded.

The output type of a tensor is the stored type of A, or the precision asked for (a copied tensor
keeps its own type). A blended tensor needs a type the precision module can write, so with no
precision chosen a model A stored in F64 or F8_E5M2 is refused (`StoredDtypeNotSupported`).
Models are recognized here (`load_models`); a ComfyUI "fp8 scaled" file is refused first. No
tensor data is read.
"""

import math
from dataclasses import dataclass
from typing import Final, Literal

from anima_merger.core.arch import add_prefix, detect_anima
from anima_merger.core.io import (
    DTYPE_SIZES,
    SafetensorsHeader,
    TensorInfo,
    refuse_scaled_fp8,
    short_text,
)
from anima_merger.core.io_tensor_data import WEIGHT_DTYPES
from anima_merger.core.io_write import PlannedTensor
from anima_merger.core.merge_errors import StoredDtypeNotSupported
from anima_merger.core.merge_request import MergeRequest
from anima_merger.core.messages import message
from anima_merger.core.precision import Precision
from anima_merger.core.remap_merge_map import merge_key_map
from anima_merger.core.safety import LoadedCheckpoint

Action = Literal["copied", "weight_zero", "unmatched", "blend"]
_WRITABLE: Final = {precision.dtype_name: precision for precision in Precision}


@dataclass(frozen=True)
class TensorStep:
    """What happens to one tensor of A; see the module text."""

    out_name: str
    source_key: str  # the key in the file of A
    info: TensorInfo  # the tensor of A
    action: Action
    weight: float | None  # None for a copied tensor
    # keys in the files of the other models: blend, and weight_zero when every model has one
    others: tuple[str, ...]
    out_dtype: str

    @property
    def encoded(self) -> bool:
        """True when the output type is not the stored type of A, so the value is encoded."""
        return self.out_dtype != self.info.dtype


@dataclass(frozen=True, eq=False)
class MergePlan:
    """The recognized models and the steps, in the order of A's data."""

    models: tuple[LoadedCheckpoint, ...]
    steps: tuple[TensorStep, ...]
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
        model = self.models[0].model
        return tuple(model.keys[step.source_key].canonical for step in self.steps)


def load_models(request: MergeRequest) -> tuple[LoadedCheckpoint, ...]:
    """Recognize every input; the weights must be for the block count of A.

    Raises ScaledFp8File (first, for any input), the errors of `detect_anima` (a LoRA is
    LoraNotCheckpoint) and BlockCountMismatch for weights made for another generation.
    """
    for header in request.inputs:
        refuse_scaled_fp8(header)
    models = tuple(LoadedCheckpoint(detect_anima(header), header) for header in request.inputs)
    request.weights.ensure_for(models[0].model.profile)
    return models


def output_prefix(request: MergeRequest, models: tuple[LoadedCheckpoint, ...]) -> str:
    """The prefix of the output keys: the one asked for, or the prefix of A."""
    return models[0].model.prefix if request.output_prefix is None else request.output_prefix


def build_plan(request: MergeRequest, models: tuple[LoadedCheckpoint, ...]) -> MergePlan:
    """The steps of the merge; A must have as many blocks as every other model or more."""
    first = models[0]
    prefix = output_prefix(request, models)
    maps = [
        merge_key_map(first.model, other.model, new_blocks=request.new_blocks)
        for other in models[1:]
    ]
    infos = sorted(first.header.tensors.values(), key=lambda info: info.data_offsets)
    steps = []
    for info in infos:
        key_info = first.model.keys[info.name]
        weight = request.weights.weight_for(key_info)
        matches = [key_map.matches[key_info.canonical].b_key for key_map in maps]
        steps.append(
            _step(
                request, first.header, info, add_prefix(key_info.canonical, prefix), weight, matches
            )
        )
    return MergePlan(models, tuple(steps), prefix)


def _step(
    request: MergeRequest,
    header: SafetensorsHeader,
    info: TensorInfo,
    out_name: str,
    weight: float | None,
    matches: list[str | None],
) -> TensorStep:
    if weight is None or info.dtype not in WEIGHT_DTYPES:
        return TensorStep(out_name, info.name, info, "copied", weight, (), info.dtype)
    precision = request.precision
    out_dtype = info.dtype if precision is None else precision.dtype_name
    others = tuple(key for key in matches if key is not None)
    paired = len(others) == len(matches)
    if weight == 0.0:  # `others` stay for the first pass of cosine, which counts this tensor
        kept = others if paired else ()
        return TensorStep(out_name, info.name, info, "weight_zero", weight, kept, out_dtype)
    if not paired:
        return TensorStep(out_name, info.name, info, "unmatched", weight, (), out_dtype)
    if out_dtype not in _WRITABLE:
        raise StoredDtypeNotSupported(
            message(
                header.path,
                f"tensor {short_text(info.name)} is stored as {info.dtype}, a type this merge "
                "cannot write back",
                "Choose a precision (fp32, bf16 or fp16) so the result is written in it",
            )
        )
    return TensorStep(out_name, info.name, info, "blend", weight, others, out_dtype)
