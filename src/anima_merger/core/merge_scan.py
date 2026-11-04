"""The first pass of the cosine methods: the similarity of each tensor A and B have in common.

The range of similarities spans every float tensor that is blended by kind and has a match in B,
including the tensors whose effective weight is 0: so the weight of one block never changes the
result of another block (setting block 0 to 0 must not move the ratios of the others). A tensor
with no pair (a block inserted in A with `keep_a`), a copied one (a buffer, the connector) and an
integer one stay out; with `from_source` an inserted block is paired with the block it was copied
from and counts. Only A and B are open, and a NaN in B is an error even at weight 0, because the
tensor is read here. The similarities are plain numbers; the tensors are freed one pair at a time.
"""

from collections.abc import Generator

from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.jobs import CancelFn, Cancelled
from anima_merger.core.merge_plan import MergePlan, TensorStep
from anima_merger.core.merge_progress import MergeProgress
from anima_merger.core.methods import CosineRange, cosine_range, tensor_similarity


def scan_steps(plan: MergePlan, method: str) -> tuple[TensorStep, ...]:
    """The steps the first pass has to read, for the cosine methods only: those with a pair."""
    if not method.startswith("cosine"):
        return ()
    return tuple(step for step in plan.steps if step.others)


def scan_bytes(steps: tuple[TensorStep, ...]) -> int:
    return sum(step.info.nbytes for step in steps)


def _similarity(reader_a: TensorReader, reader_b: TensorReader, step: TensorStep) -> float:
    """The similarity of one pair; both tensors are freed when this returns, before the next
    pair is read (a generator would keep its locals alive across the yield)."""
    return tensor_similarity(reader_a.read(step.source_key), reader_b.read(step.others[0]))


def _pairs(
    plan: MergePlan, steps: tuple[TensorStep, ...], cancel: CancelFn | None
) -> Generator[tuple[str, float, int]]:
    first, second = plan.models[0], plan.models[1]
    with open_tensors(first.header) as reader_a, open_tensors(second.header) as reader_b:
        for step in steps:
            if cancel is not None and cancel():  # asked before each pair is read
                raise Cancelled
            yield step.out_name, _similarity(reader_a, reader_b, step), step.info.nbytes


def first_pass(
    plan: MergePlan,
    steps: tuple[TensorStep, ...],
    progress: MergeProgress,
    cancel: CancelFn | None,
) -> tuple[dict[str, float], CosineRange | None]:
    """The similarity of every step and the range they span (None when there is no step)."""
    similarities: dict[str, float] = {}
    if not steps:
        return similarities, None
    done = 0
    stream = _pairs(plan, steps, cancel)
    try:
        for name, similarity, size in stream:
            similarities[name] = similarity
            done += size
            progress.scanned(done)
    finally:
        stream.close()
    return similarities, cosine_range(similarities.values())
