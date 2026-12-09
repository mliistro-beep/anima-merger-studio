"""The part of a LoRA update that rounding to the output precision takes away.

For a changed tensor, with `W` the stored value, `U` the update and `S` the output decoded back
to float32, the loss is ||(S - W) - U|| / ||U||: 0 when the precision holds the update exactly,
1 when the rounding erased it entirely (an update smaller than half the spacing of the values
near W, which is about 0.4% of |W| in bf16). Not measured, and not counted in `measured`:
tensors with no update, tensors written in fp32 (nothing is rounded, so the loss is 0 by
definition and decoding them would only cost time) and updates or results that are not finite
(a NaN must not poison the mean).

The loss is an estimate of the numbers, not of how the images change. ComfyUI runs Anima in bf16
by default on a GPU that supports it and rounds a LoRA applied at generation time the same way, so
the same loss happens when the LoRA is loaded normally (probabile): the warning of
`rounding_findings` (above `LOSS_WARNING_THRESHOLD`, a rule of thumb) is information, and fp32 only
helps programs that run the model in fp32.
"""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from anima_merger.core.precision import Precision
from anima_merger.core.safety_types import Code, Finding, Reliability, warning

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

LOSS_WARNING_THRESHOLD = 0.10  # 10%: a rule of thumb, not measured on images


@dataclass(frozen=True)
class RoundingStats:
    """The loss over the measured tensors: how many, the mean, the worst one (0 and None when
    none was measured, as for an fp32 output)."""

    measured: int
    mean: float
    worst: float
    worst_name: str | None  # the output name of the worst tensor; None when none was measured


class RoundingTally:
    """Collects the loss of each changed tensor: the only mutable object of this module."""

    def __init__(self) -> None:
        self._measured = 0
        self._total = 0.0
        self._worst = 0.0
        self._worst_name: str | None = None

    def add(self, name: str, loss: float | None) -> None:
        """Count one tensor; a tensor whose loss is None (no update to measure) is skipped."""
        if loss is None:
            return
        self._measured += 1
        self._total += loss
        if self._worst_name is None or loss > self._worst:
            self._worst, self._worst_name = loss, name

    def stats(self) -> RoundingStats:
        mean = self._total / self._measured if self._measured else 0.0
        return RoundingStats(self._measured, mean, self._worst, self._worst_name)


def decode_stored(
    data: "ReadableBuffer", precision: Precision, shape: tuple[int, ...]
) -> torch.Tensor:
    """The bytes of an encoded tensor read back as a new float32 tensor of `shape`.

    A writable buffer (what the encoder returns) is read in place; a read-only one is copied
    first, because torch needs writable memory."""
    view = memoryview(data)
    buffer = bytearray(view) if view.readonly else view
    stored = torch.frombuffer(buffer, dtype=precision.torch_dtype)
    return stored.reshape(shape).to(torch.float32)


def rounding_loss(
    original: torch.Tensor, update: torch.Tensor, decoded: torch.Tensor
) -> float | None:
    """||(decoded - original) - update|| / ||update||, or None when the update is zero or the
    result is not a finite number."""
    size = float(update.norm())
    if size == 0.0 or not math.isfinite(size):
        return None
    error = float((decoded - original).sub_(update).norm())
    return error / size if math.isfinite(error) else None


def measured_loss(
    original: torch.Tensor, update: torch.Tensor, data: "ReadableBuffer", precision: Precision
) -> float | None:
    """`rounding_loss` of an encoded tensor: decodes `data` only when there is something to
    measure (an update, and a precision that rounds)."""
    if precision is Precision.FP32 or not bool(update.any()):
        return None
    return rounding_loss(original, update, decode_stored(data, precision, tuple(original.shape)))


_FACT = (
    "The same happens when ComfyUI or Krita applies this LoRA to a {p} model at generation time "
    "(ComfyUI runs Anima in bf16 by default), so the baked model should behave like the LoRA "
    "loaded normally (probabile). Saving as fp32 keeps the whole update only for programs that "
    "run the model in fp32 (in ComfyUI the --fp32-unet option); otherwise it only makes the file "
    "twice as large"
)


def rounding_findings(stats: RoundingStats, precision: Precision) -> tuple[Finding, ...]:
    """The information above the threshold (none for fp32, which holds the update)."""
    if precision is Precision.FP32 or stats.measured == 0:
        return ()
    limit = f"{LOSS_WARNING_THRESHOLD:.0%}"
    fact = _FACT.format(p=precision.value)
    worst = f"the tensor {stats.worst_name} lost {stats.worst:.1%}"
    if stats.mean > LOSS_WARNING_THRESHOLD:
        return (
            _rounding(
                f"On average {stats.mean:.1%} of the update of the LoRA is below the resolution of "
                f"{precision.value} and was rounded away, more than {limit} ({stats.measured} "
                f"tensors measured; worst: {worst}). {fact}"
            ),
        )
    if stats.worst > LOSS_WARNING_THRESHOLD:
        return (
            _rounding(
                f"Most of the update of the LoRA is kept ({stats.mean:.1%} lost on average), "
                f"but {worst}, more than {limit}: that part is below the resolution of "
                f"{precision.value} and was rounded away. {fact}"
            ),
        )
    return ()


def _rounding(text: str) -> Finding:
    """The loss is measured; that the baked model behaves like the LoRA loaded is probable."""
    return warning(Code.BAKE_ROUNDING_LOSS, text, Reliability.PROBABLE)
