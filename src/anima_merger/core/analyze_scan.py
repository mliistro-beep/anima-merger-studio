"""Read all the weights of an Anima checkpoint once: integrity and the norm of each part.

One tensor at a time (the reader is told `require_finite=False`, so a NaN is a finding and not a
failure), so the peak memory is about one tensor. Results are bounded: names are kept up to
`MAX_LISTED` with exact totals.

- non-finite: a tensor with at least one NaN or infinity; the values of each kind are counted.
  The norms leave the non-finite values out.
- too_large: an F64 tensor with a finite value past the float32 range (about 3.4e38): the math
  of this app is float32, so the value cannot be used as it is, but the file is not necessarily
  damaged. Counted apart; found by looking at the stored values again (see `_split_infinities`).
- zero: a tensor whose values are all exactly 0 (a tensor with a NaN is never zero). All-zero
  tensors can be normal: the blocks inserted when Anima was expanded to 40 and 52 blocks were
  made with output projections and adaLN modulations set to zero (probable).
- skipped: stored in a dtype that is not a weight dtype (integers...); never read.
"""

from collections import Counter, defaultdict

import torch

from anima_merger.core.analyze_math import norm, sum_squares
from anima_merger.core.analyze_types import (
    FLOAT_DTYPES,
    NormRow,
    WeightScan,
    bounded,
)
from anima_merger.core.arch import AnimaModel
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn


def _label(model: AnimaModel, key: str) -> tuple[str, int | None]:
    info = model.keys[key]
    if info.block is not None:
        return f"blocks.{info.block}", info.block
    return info.group, None


def _split_infinities(
    reader: TensorReader, key: str, dtype: str, infinities: int
) -> tuple[int, int]:
    """(real infinities, finite values too large for float32) among the `infinities` that the
    float32 conversion produced. Only an F64 tensor can have the second kind: its stored values
    are looked at again (a rare path, so the second read is not a cost)."""
    if dtype != "F64" or infinities == 0:
        return infinities, 0
    stored = torch.frombuffer(
        bytearray(reader.read_raw(key, require_finite=False)), dtype=torch.float64
    )
    real = int(torch.isinf(stored).sum())
    return real, infinities - real


def _rows(
    blocks: dict[str, int | None],
    tensors: Counter[str],
    parameters: Counter[str],
    squares: defaultdict[str, float],
) -> tuple[NormRow, ...]:
    """The norm rows: the main blocks in order, then the other groups by name."""
    return tuple(
        NormRow(label, blocks[label], tensors[label], parameters[label], norm(squares[label]))
        for label in sorted(blocks, key=lambda x: (blocks[x] is None, blocks[x] or 0, x))
    )


def scan_weights(
    header: SafetensorsHeader,
    model: AnimaModel,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> WeightScan:
    """Read every weight tensor of the file and summarize it."""
    keys = [key for key in model.keys if header.tensors[key].dtype in FLOAT_DTYPES]
    total = sum(header.tensors[key].nbytes for key in keys)
    non_finite: list[str] = []
    zero: list[str] = []
    too_large: list[str] = []
    nan_values = inf_values = too_large_values = done = 0
    squares: defaultdict[str, float] = defaultdict(float)
    tensors: Counter[str] = Counter()
    parameters: Counter[str] = Counter()
    blocks: dict[str, int | None] = {}
    with open_tensors(header) as reader:
        for key in keys:
            if cancel is not None and cancel():
                raise Cancelled
            values = reader.read(key, require_finite=False)
            label, block = _label(model, key)
            blocks[label] = block
            tensors[label] += 1
            parameters[label] += values.numel()
            nans = int(torch.isnan(values).sum())
            infs, big = _split_infinities(
                reader, key, header.tensors[key].dtype, int(torch.isinf(values).sum())
            )
            if nans or infs:
                non_finite.append(key)
                nan_values += nans
                inf_values += infs
            elif big:
                too_large.append(key)
                too_large_values += big
            if nans or infs or big:
                values = torch.where(torch.isfinite(values), values, torch.zeros_like(values))
            if not (nans or infs or big) and values.numel() and not bool(values.any()):
                zero.append(key)
            squares[label] += sum_squares(values)
            done += header.tensors[key].nbytes
            del values
            if progress is not None:
                progress(done, total)
    rows = _rows(blocks, tensors, parameters, squares)
    return WeightScan(
        tensors_read=len(keys),
        tensors_skipped=len(header.tensors) - len(keys),
        non_finite=bounded(non_finite),
        nan_values=nan_values,
        inf_values=inf_values,
        too_large=bounded(too_large),
        too_large_values=too_large_values,
        zero=bounded(zero),
        norms=rows,
    )
