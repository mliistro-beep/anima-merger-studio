"""Comparison of two Anima checkpoints: how far apart are they, block by block.

`compare_checkpoints(a, b)` reads the tensors of both files in pairs, one pair at a time, and
reports for the tensors that meet (see `core.remap_merge_map`, the same pairing a merge uses, so
it works across generations): the L2 norm of delta = A - B, the relative distance
`||delta|| / ||A||`, the cosine of A and B, and how many tensors are identical (same dtype and
same bits). Everything is summed in float64 (see `core.analyze_math`) and aggregated per block
(in A's numbering, with the block of B it met), per component of the blocks (self_attn,
cross_attn, mlp, adaln), per group outside the blocks, and in two overall totals.

The two overall totals are kept apart on purpose: main blocks, and everything else (x_embedder,
t_embedder, llm_adapter, final_layer). One tensor outside the blocks, the llm_adapter embedding,
holds about a quarter of a billion values by itself, so a single total over all tensors is
dominated by it: measured on a real pair of files, that total gave 0.01% while the blocks were
at 0.6-1.1%. There is deliberately no combined total.

Order of the models. The larger model is A, as in a merge: the pairing is defined from the
larger to the smaller. Giving the smaller one first is not an error, because a comparison writes
nothing and delta and cosine do not depend on the order; the files are swapped, `swapped` says
so, and the relative distance is measured against the larger model. Reliability: the numbers are
exact for the files; whether a small distance means the images will look alike is to verify.

Tensors that are not compared are listed with counts, never hidden, by side, group and reason:
`inserted_block` (a block that only A has: blocks added when Anima grew), `copied_not_compared`
(pos_embedder buffers and the Semantic Connector: a merge copies them from A as they are, not
blended, so they are not compared; nothing is claimed about whether they were trained),
`not_used` (tensors of B that a merge does not use), `shape_differs` (the two tensors have other
shapes) and `dtype_not_read` (stored in a dtype that is not a weight dtype).

Distances are computed in float32: every value is converted to float32 first (the sums are
float64), so for an F64 file a difference below float32 resolution shows as 0. `identical` is
about the stored bits (F64 tensors are compared as stored), so it can be lower than the distances
suggest, and -0.0 and 0.0 are different.

A tensor with a NaN or infinity stops the comparison with the reader's error: run `analyze` first.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import get_args

import torch

from anima_merger.core.analyze_compare_types import (
    BlockDistance,
    Comparison,
    ComponentDistance,
    DistanceStats,
    GroupDistance,
    UnmatchedGroup,
)
from anima_merger.core.analyze_math import PairSums, norm, pair_sums
from anima_merger.core.analyze_types import FLOAT_DTYPES
from anima_merger.core.arch import AnimaModel, detect_anima
from anima_merger.core.arch.layout import Component
from anima_merger.core.io import SafetensorsHeader, TensorInfo, refuse_scaled_fp8
from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn
from anima_merger.core.remap_merge_map import merge_key_map

COMPONENTS: tuple[str, ...] = get_args(Component)
INSERTED_BLOCK = "inserted_block"
COPIED = "copied_not_compared"
NOT_USED = "not_used"
SHAPE_DIFFERS = "shape_differs"
DTYPE_NOT_READ = "dtype_not_read"


@dataclass(frozen=True)
class Totals:
    """Running sums of a group of tensor pairs."""

    tensors: int = 0
    parameters: int = 0
    identical: int = 0
    sums: PairSums = PairSums(0.0, 0.0, 0.0, 0.0)

    def plus(self, other: "Totals") -> "Totals":
        a, b = self.sums, other.sums
        return Totals(
            self.tensors + other.tensors,
            self.parameters + other.parameters,
            self.identical + other.identical,
            PairSums(
                a.a_squares + b.a_squares,
                a.b_squares + b.b_squares,
                a.dot + b.dot,
                a.delta_squares + b.delta_squares,
            ),
        )

    def stats_or_none(self) -> DistanceStats | None:
        """The statistics, or None when no tensor was compared."""
        return self.stats() if self.tensors else None

    def stats(self) -> DistanceStats:
        s = self.sums
        a_norm, b_norm = norm(s.a_squares), norm(s.b_squares)
        delta = norm(s.delta_squares)
        cosine = None
        if a_norm > 0 and b_norm > 0:
            cosine = max(-1.0, min(1.0, s.dot / (a_norm * b_norm)))
        return DistanceStats(
            self.tensors,
            self.parameters,
            self.identical,
            delta,
            a_norm,
            b_norm,
            delta / a_norm if a_norm > 0 else None,
            cosine,
        )


def combine(items: list[Totals]) -> Totals:
    total = Totals()
    for item in items:
        total = total.plus(item)
    return total


@dataclass(frozen=True)
class _Pair:
    key_a: str
    key_b: str
    block: int | None
    component: str
    group: str


def _ordered(
    header_a: SafetensorsHeader, header_b: SafetensorsHeader
) -> tuple[SafetensorsHeader, SafetensorsHeader, AnimaModel, AnimaModel, bool]:
    for header in (header_a, header_b):
        refuse_scaled_fp8(header)
    model_a, model_b = detect_anima(header_a), detect_anima(header_b)
    if model_a.block_count < model_b.block_count:
        return header_b, header_a, model_b, model_a, True
    return header_a, header_b, model_a, model_b, False


def _unmatched_key(
    counts: Counter[tuple[str, str, str]],
    params: Counter[tuple[str, str, str]],
    side: str,
    group: str,
    reason: str,
    info: TensorInfo,
) -> None:
    counts[(side, group, reason)] += 1
    size = 1
    for dim in info.shape:
        size *= dim
    params[(side, group, reason)] += size


def _plan(
    header_a: SafetensorsHeader,
    header_b: SafetensorsHeader,
    model_a: AnimaModel,
    model_b: AnimaModel,
) -> tuple[list[_Pair], tuple[UnmatchedGroup, ...], dict[int, int]]:
    """The pairs to read, the tensors left out, and the block of B each block of A meets (from
    the key map, so it is known even when every pair of the block was left out)."""
    key_map = merge_key_map(model_a, model_b)
    pairs: list[_Pair] = []
    sources: dict[int, int] = {}
    counts: Counter[tuple[str, str, str]] = Counter()
    params: Counter[tuple[str, str, str]] = Counter()
    for info in model_a.keys.values():
        match = key_map.matches[info.canonical]
        tensor_a = header_a.tensors[info.key]
        if match.b_key is None:
            reason = INSERTED_BLOCK if info.block is not None else COPIED
            _unmatched_key(counts, params, "A", info.group, reason, tensor_a)
            continue
        info_b = model_b.keys[match.b_key]
        if info.block is not None and info_b.block is not None:
            sources[info.block] = info_b.block
        tensor_b = header_b.tensors[match.b_key]
        skipped = _skip_reason(tensor_a, tensor_b)
        if skipped is not None:
            _unmatched_key(counts, params, "A", info.group, skipped, tensor_a)
            continue
        pairs.append(
            _Pair(
                info.key,
                match.b_key,
                info.block,
                info.component or "other",
                info.group,
            )
        )
    for key in key_map.unused_b_keys:
        _unmatched_key(
            counts, params, "B", model_b.keys[key].group, NOT_USED, header_b.tensors[key]
        )
    rows = tuple(
        UnmatchedGroup(side, group, reason, counts[k], params[k])
        for k in counts
        for side, group, reason in [k]
    )
    return pairs, rows, sources


def _skip_reason(a: TensorInfo, b: TensorInfo) -> str | None:
    if a.dtype not in FLOAT_DTYPES or b.dtype not in FLOAT_DTYPES:
        return DTYPE_NOT_READ
    if a.shape != b.shape:
        return SHAPE_DIFFERS
    return None


def _identical(
    reader_a: TensorReader, reader_b: TensorReader, pair: _Pair, a: torch.Tensor, b: torch.Tensor
) -> bool:
    """Same dtype and the same stored bits.

    For F16, BF16, F32 and fp8 the float32 conversion keeps every bit pattern, so the converted
    values are compared. An F64 tensor loses bits in that conversion, so its stored bytes are
    compared instead (read again: F64 checkpoints are rare). -0.0 and 0.0 are different bits.
    """
    dtype_a = reader_a.header.tensors[pair.key_a].dtype
    if dtype_a != reader_b.header.tensors[pair.key_b].dtype:
        return False
    if dtype_a == "F64":
        raw_a = reader_a.read_raw(pair.key_a, require_finite=False)
        return raw_a == reader_b.read_raw(pair.key_b, require_finite=False)
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def _measure(reader_a: TensorReader, reader_b: TensorReader, pair: _Pair) -> Totals:
    """The totals of one pair; both tensors are freed when this returns."""
    a = reader_a.read(pair.key_a)
    b = reader_b.read(pair.key_b)
    same = _identical(reader_a, reader_b, pair, a, b)
    return Totals(1, a.numel(), int(same), pair_sums(a, b))


def _run(
    header_a: SafetensorsHeader,
    header_b: SafetensorsHeader,
    pairs: list[_Pair],
    progress: ProgressFn | None,
    cancel: CancelFn | None,
) -> list[tuple[_Pair, Totals]]:
    total = sum(header_a.tensors[p.key_a].nbytes + header_b.tensors[p.key_b].nbytes for p in pairs)
    done = 0
    results: list[tuple[_Pair, Totals]] = []
    with open_tensors(header_a) as reader_a, open_tensors(header_b) as reader_b:
        for pair in pairs:
            if cancel is not None and cancel():
                raise Cancelled
            results.append((pair, _measure(reader_a, reader_b, pair)))
            done += header_a.tensors[pair.key_a].nbytes + header_b.tensors[pair.key_b].nbytes
            if progress is not None:
                progress(done, total)
    return results


def _blocks(
    results: list[tuple[_Pair, Totals]], count: int, sources: Mapping[int, int]
) -> tuple[tuple[BlockDistance, ...], tuple[ComponentDistance, ...]]:
    cells: dict[tuple[int, str], Totals] = {}
    for pair, totals in results:
        if pair.block is not None:
            cell = (pair.block, pair.component)
            cells[cell] = cells.get(cell, Totals()).plus(totals)
    rows = []
    for block in range(count):
        parts = {c: cells[(block, c)] for c in _component_names(cells) if (block, c) in cells}
        rows.append(
            BlockDistance(
                block,
                sources.get(block),
                combine(list(parts.values())).stats_or_none(),
                tuple(ComponentDistance(c, t.stats()) for c, t in parts.items()),
            )
        )
    names = _component_names(cells)
    components = tuple(
        ComponentDistance(c, combine([t for (_, name), t in cells.items() if name == c]).stats())
        for c in names
    )
    return tuple(rows), components


def _component_names(cells: Mapping[tuple[int, str], Totals]) -> list[str]:
    present = {name for _, name in cells}
    return [c for c in (*COMPONENTS, "other") if c in present]


def compare_checkpoints(
    header_a: SafetensorsHeader,
    header_b: SafetensorsHeader,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> Comparison:
    """Compare two checkpoints tensor by tensor; see the module text for what is reported."""
    head_a, head_b, model_a, model_b, swapped = _ordered(header_a, header_b)
    pairs, unmatched, sources = _plan(head_a, head_b, model_a, model_b)
    results = _run(head_a, head_b, pairs, progress, cancel)
    blocks, components = _blocks(results, model_a.block_count, sources)
    extras: dict[str, Totals] = {}
    for pair, totals in results:
        if pair.block is None:
            extras[pair.group] = extras.get(pair.group, Totals()).plus(totals)
    return Comparison(
        name_a=head_a.path.name,
        name_b=head_b.path.name,
        generation_a=model_a.generation,
        generation_b=model_b.generation,
        blocks_a=model_a.block_count,
        blocks_b=model_b.block_count,
        swapped=swapped,
        main_blocks=combine([t for p, t in results if p.block is not None]).stats_or_none(),
        extras=combine(list(extras.values())).stats_or_none(),
        blocks=blocks,
        components=components,
        groups=tuple(GroupDistance(g, t.stats()) for g, t in extras.items()),
        unmatched=unmatched,
    )
