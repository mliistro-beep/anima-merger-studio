"""The weights part of the LoRA analysis: how big the update of each module is.

The update of a module is dW = scale * up @ down (scale = alpha / rank). It is measured without
building dW (up to 8192 x 2048 in Anima), module by module, with the down and up matrices of one
module in memory at a time:

- energy = ||dW||_F^2 from the two rank x rank Gram matrices (`blockmap.norms.delta_energy`, the
  very function of the block map, so the cells here equal `lora_block_map` on a 28-block LoRA);
- the singular values of dW from the two QRs and the small core (`core_singular_values`), for the
  EFFECTIVE RANK: the smallest rank whose singular values hold 90% (and 95%) of the energy. A
  module trained at rank 32 with an effective rank of 6 uses a fraction of its capacity.
  0 means the module has no update at all.

The heatmap data (`CellRow`) is the energy per (block, component) of the main blocks and per
group outside them, for every generation. The text encoder is counted apart. A module whose norm
is exactly 0, or below `NEAR_ZERO_RATIO` of the largest module norm of the LoRA, is listed as
negligible (an alpha of 0, a layer that never trained, or a block added when Anima was expanded:
probable causes, not known). A tensor with NaN or an infinity is a result, not an error: that
module has a `problem` and is left out of the sums. A file that changed on disk, an unreadable
file or a cancel raise. The numbers are measured on the file: certain; what a large or small
module means for the images is to verify on Anima.
"""

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Final

import torch

from anima_merger.core.analyze_types import bounded
from anima_merger.core.blockmap.errors import InvalidFactors
from anima_merger.core.blockmap.norms import delta_energy
from anima_merger.core.escape import escape_for_record
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.io_tensor_data import TensorReader, TensorReadError, open_tensors
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn
from anima_merger.core.lora_analysis_types import (
    CellRow,
    ModuleRow,
    TextEncoderTotals,
    WeightMeasures,
)
from anima_merger.core.lora_format import LoraModule, ParsedLora
from anima_merger.core.lora_merge_factors import core_singular_values

NEAR_ZERO_RATIO: Final = 1e-6
ENERGY_FRACTIONS: Final = (0.90, 0.95)
_FRACTION_SLACK: Final = 1e-9  # exactly 90% of equal values counts as reached
_MAX_PROBLEM_CHARS: Final = 300
TOO_LARGE_PROBLEM: Final = "values too large to measure; the file is damaged or not a normal LoRA"

_CellId = tuple[int | None, str | None, str | None]  # (block, component, group)


def effective_ranks(singular_values: torch.Tensor) -> tuple[int, int]:
    """The smallest number of singular values that hold 90% and 95% of the energy (their
    squares); (0, 0) when there is no energy."""
    energy = singular_values.to(torch.float64).square()
    total = float(energy.sum())
    if not total > 0.0:
        return 0, 0
    cumulative = torch.cumsum(energy, dim=0) / total
    count = int(cumulative.numel())
    ranks = [
        min(int((cumulative < fraction * (1.0 - _FRACTION_SLACK)).sum()) + 1, count)
        for fraction in ENERGY_FRACTIONS
    ]
    return ranks[0], ranks[1]


def _spectrum_ranks(down: torch.Tensor, up: torch.Tensor) -> tuple[int, int]:
    """The effective ranks of `up @ down`. Both matrices are first divided by their largest
    absolute value: the ranks come from ratios of energy, which scaling does not change, and
    the float32 QR then cannot overflow on finite values near 3e38."""
    scaled = []
    for matrix in (down, up):
        biggest = float(matrix.abs().max())
        scaled.append(matrix / biggest if biggest > 0.0 else matrix)
    return effective_ranks(core_singular_values(scaled[0], scaled[1]))


def _measure(reader: TensorReader, module: LoraModule, row: ModuleRow) -> ModuleRow:
    try:
        down = reader.read(module.down_key)
        up = reader.read(module.up_key)
    except TensorReadError as error:
        return replace(row, problem=escape_for_record(error.problem, limit=_MAX_PROBLEM_CHARS))
    try:
        energy = delta_energy(down, up, module.scale)
    except InvalidFactors:
        return replace(row, problem=TOO_LARGE_PROBLEM)
    measured = replace(row, norm=math.sqrt(energy), energy=energy)
    if energy <= 0.0:
        return replace(measured, effective_rank_90=0, effective_rank_95=0)
    try:
        ranks = _spectrum_ranks(down, up)
    except (
        RuntimeError,
        OverflowError,
        ValueError,
        InvalidFactors,
    ):  # LinAlgError is a RuntimeError
        return replace(measured, problem=TOO_LARGE_PROBLEM)
    return replace(measured, effective_rank_90=ranks[0], effective_rank_95=ranks[1])


def _cell_id(row: ModuleRow, module: LoraModule) -> _CellId:
    if row.block is not None:
        return row.block, row.component, None
    return None, None, module.target.group


def _cells(
    rows: Sequence[ModuleRow], modules: Sequence[LoraModule]
) -> tuple[tuple[CellRow, ...], float, int]:
    """(the heatmap cells, the DiT energy, the DiT modules measured)."""
    parts: dict[_CellId, list[float]] = {}
    for row, module in zip(rows, modules, strict=True):
        if row.group != "text_encoder" and row.energy is not None:
            parts.setdefault(_cell_id(row, module), []).append(row.energy)
    total = math.fsum(energy for values in parts.values() for energy in values)
    cells = tuple(
        CellRow(
            block=block,
            component=component,
            target_group=group,
            modules=len(values),
            energy=(energy := math.fsum(values)),
            norm=math.sqrt(energy),
            share=energy / total if total > 0.0 else 0.0,
        )
        for (block, component, group), values in parts.items()
    )
    return cells, total, sum(len(values) for values in parts.values())


def _summary(
    block_count: int, rows: Sequence[ModuleRow], modules: Sequence[LoraModule]
) -> WeightMeasures:
    cells, dit_energy, dit_modules = _cells(rows, modules)
    text = [r.energy for r in rows if r.group == "text_encoder" and r.energy is not None]
    text_energy = math.fsum(text)
    norms = {r.module: r.norm for r in rows if r.norm is not None}
    biggest = max(norms.values(), default=0.0)
    threshold = NEAR_ZERO_RATIO * biggest
    return WeightMeasures(
        block_count=block_count,
        cells=cells,
        dit_modules=dit_modules,
        dit_energy=dit_energy,
        dit_norm=math.sqrt(dit_energy),
        text_encoder=TextEncoderTotals(len(text), text_energy, math.sqrt(text_energy)),
        max_module_norm=biggest,
        near_zero_threshold=threshold,
        zero_modules=sum(1 for norm in norms.values() if norm == 0.0),
        negligible=bounded(name for name, norm in norms.items() if norm == 0.0 or norm < threshold),
        unreadable=bounded(r.module for r in rows if r.problem is not None),
    )


def measure_weights(
    header: SafetensorsHeader,
    parsed: ParsedLora,
    rows: tuple[ModuleRow, ...],
    block_count: int,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> tuple[tuple[ModuleRow, ...], WeightMeasures]:
    """The rows with their measures filled in, and the totals and heatmap cells.

    `rows` come from the header part, in the order of the modules of `parsed` (DiT first, then
    the text encoder). The file is opened once; `cancel()` is asked before each module (True
    raises `Cancelled`) and `progress(done, total)` is called after each one.
    """
    modules = (*parsed.modules, *parsed.text_encoder_modules)
    measured: list[ModuleRow] = []
    with open_tensors(header) as reader:
        for done, (module, row) in enumerate(zip(modules, rows, strict=True), start=1):
            if cancel is not None and cancel():
                raise Cancelled
            measured.append(_measure(reader, module, row))
            if progress is not None:
                progress(done, len(modules))
    return tuple(measured), _summary(block_count, measured, modules)
