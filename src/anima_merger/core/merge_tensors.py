"""Run the plan of a merge over the open files, one tensor at a time.

`merged_tensors` is a generator for `core.io_write.write_safetensors`: each tensor of the output
is made when the writer asks for it and released after it is written, so memory stays at about
the inputs and the result of one tensor. It opens every source once and closes them when it is
exhausted or closed. Math is float32; encoding goes through `core.precision`.
"""

from collections.abc import Generator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from anima_merger.core import methods
from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.merge_errors import MergeError
from anima_merger.core.merge_plan import MergePlan, TensorStep
from anima_merger.core.merge_snapshot import FileStamp, verify_stamps
from anima_merger.core.methods import CosineRange
from anima_merger.core.precision import LossTally, Precision, encode_stored, encode_tensor

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

_PRECISIONS = {precision.dtype_name: precision for precision in Precision}


@dataclass
class MergeCounts:
    """Tensors seen so far, by what happened to them: the only mutable part of a merge run."""

    blended: int = 0
    copied: int = 0
    kept_weight_zero: int = 0
    kept_unmatched: int = 0
    reencoded: int = 0


def blend(
    method: str,
    tensors: Sequence[torch.Tensor],
    weight: float,
    similarity: float | None,
    span: CosineRange | None,
) -> torch.Tensor:
    """The float32 result of `method` for one tensor; `tensors` are A, B, C... in role order."""
    first = tensors[0]
    if method == "weighted_sum":
        return methods.weighted_sum(first, tensors[1], weight)
    if method == "slerp":
        return methods.slerp(first, tensors[1], weight)
    if method == "add_difference":
        return methods.add_difference(first, tensors[1], tensors[2], weight)
    if method == "model_stock":
        return methods.model_stock(first, tensors[1:], weight)
    if similarity is None or span is None:
        raise MergeError(
            f"the method {method} needs the numbers of the first pass over the tensors, and "
            "they are missing. This is a bug of the app: report it with the models used"
        )
    cosine = methods.cosine_a if method == "cosine_a" else methods.cosine_b
    return cosine(first, tensors[1], similarity, span, weight)


def _encoded(
    tensor: torch.Tensor, step: TensorStep, path: Path, tally: LossTally
) -> "ReadableBuffer":
    encoded = encode_tensor(tensor, _PRECISIONS[step.out_dtype], path=path, name=step.out_name)
    tally.add(encoded)
    return encoded.data


def merged_tensors(
    plan: MergePlan,
    method: str,
    similarities: dict[str, float],
    span: CosineRange | None,
    counts: MergeCounts,
    tally: LossTally,
    stamps: Sequence[FileStamp] = (),
) -> Generator[tuple[str, "ReadableBuffer"]]:
    """The tensors of the output in plan order, made one at a time; see the module text.

    When the last tensor has been handed over, the sources are checked against `stamps`
    (`core.merge_snapshot`) before the generator ends: the writer asks for one more item after
    the last tensor and publishes only when it gets none, so a source that changed raises
    FileChanged from here and nothing is published."""
    path = plan.models[0].header.path
    with ExitStack() as stack:
        readers = [stack.enter_context(open_tensors(m.header)) for m in plan.models]
        for step in plan.steps:
            yield (
                step.out_name,
                _one(step, readers, method, similarities, span, counts, tally, path),
            )
        verify_stamps(stamps)


def _one(
    step: TensorStep,
    readers: list[TensorReader],
    method: str,
    similarities: dict[str, float],
    span: CosineRange | None,
    counts: MergeCounts,
    tally: LossTally,
    path: Path,
) -> "ReadableBuffer":
    """One tensor made and encoded; its float32 inputs are freed when this returns."""
    first = readers[0]
    counts.reencoded += step.encoded
    if step.action == "blend":
        counts.blended += 1
        inputs = [first.read(step.source_key)]
        inputs += [r.read(key) for r, key in zip(readers[1:], step.others, strict=True)]
        weight = step.weight or 0.0
        result = blend(method, inputs, weight, similarities.get(step.out_name), span)
        return _encoded(result, step, path, tally)
    if step.action == "copied":
        counts.copied += 1
    elif step.action == "weight_zero":
        counts.kept_weight_zero += 1
    else:
        counts.kept_unmatched += 1
    if not step.encoded:
        return first.read_raw(step.source_key)
    return encode_stored(first, path, step.info, _PRECISIONS[step.out_dtype], tally)
