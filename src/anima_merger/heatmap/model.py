"""The data model of a heat map: values per block (and per part of the block), a title, the unit,
the reliability labels, and the levels and the legend derived from them. No Qt, no I/O.

A map has one `HeatRow` per part (attention, MLP, adaLN, ...: only the parts a measure exists
for; one row with no part when the measure has none), and one value per block, in block order;
None is a block with no value ("no data": not measured, which is not the same as 0). The number
of blocks comes from the result the map is built from, never from a constant.

Two modes: `SINGLE` (one measure: a sequential scale from 0, so no negative value is allowed) and
`COMPARISON` (the difference between two things, the first minus the second: a diverging scale,
positive "more in the first", negative "more in the second").

Scale of a single map: `OPEN` goes from 0 to the largest value of the data (a measure with no
upper limit: norms, distances, shares that split 100 over the blocks), `FIXED` goes from 0 to
`fixed_maximum` (a measure with a known range, for example 0 to 1: a small value then stays a
small block instead of filling the scale). The builder decides from what the measure is. The
comparison mode is always open (symmetric around 0, up to the largest size).

The levels and the legend are worked out once, when the map is built. The legend holds data
(sides, steps, extremes, kind of scale), not sentences: the renderer words it.

Reliability: `reliability` is the label of the numbers (the measure on the weights is "certo").
A `Reading` is a sentence about what the numbers mean for the images; it can be at most
"probabile", because no such reading is verified on Anima.
"""

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import get_args

from anima_merger.core.methods_registry import Reliability
from anima_merger.heatmap.errors import InvalidHeatmapData
from anima_merger.heatmap.levels import (
    DIVERGING_STEPS,
    LEVELS,
    diverging_level,
    largest,
    single_level,
)

RELIABILITIES: tuple[str, ...] = get_args(Reliability)
_CERTAIN: Reliability = "certo"


class Mode(StrEnum):
    SINGLE = "single"
    COMPARISON = "comparison"


class ScaleKind(StrEnum):
    OPEN = "open"  # from 0 (or minus) to the largest value of the data
    FIXED = "fixed"  # from 0 to a range known from what the measure is


@dataclass(frozen=True)
class Reading:
    """What the numbers might mean, with its label (never "certo")."""

    text: str
    reliability: Reliability

    def __post_init__(self) -> None:
        if self.reliability not in RELIABILITIES or self.reliability == _CERTAIN:
            raise InvalidHeatmapData(
                f"a reading of the numbers ({self.text!r}) cannot be labelled "
                f"{self.reliability!r}: only the measure on the weights is certo. Label it "
                "'probabile' or 'da verificare su Anima'"
            )


@dataclass(frozen=True)
class HeatRow:
    """The values of one part of the blocks, one per block; None is a block with no value."""

    part: str | None
    values: tuple[float | None, ...]


@dataclass(frozen=True)
class Legend:
    """The scale of a map: from `minimum` to `maximum` in `steps` steps (per side in comparison
    mode), the kind of scale, the sides of a comparison (`low_side` is the one the negative
    values belong to, `high_side` the positive ones; None in single mode) and whether there is
    anything to show."""

    mode: Mode
    scale: ScaleKind
    minimum: float
    maximum: float
    unit: str
    steps: int
    low_side: str | None
    high_side: str | None
    all_zero: bool  # there are values and all of them are 0
    has_data: bool  # at least one block has a value


def _check_value(value: object, where: str, mode: Mode) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidHeatmapData(
            f"{where} holds {value!r}, which is not a number. Give numbers, or None for a block "
            "with no value"
        )
    if not math.isfinite(value):
        raise InvalidHeatmapData(
            f"{where} holds {value!r}, which is not a finite number. Leave the block out (None) "
            "instead of giving NaN or infinity"
        )
    if value < 0 and mode is Mode.SINGLE:
        raise InvalidHeatmapData(
            f"{where} holds {value!r}: a negative value cannot be drawn on a scale that starts "
            "at 0. Use the comparison mode for a difference between two things"
        )


@dataclass(frozen=True)
class Heatmap:
    """A map of one measure over the blocks; see the module text."""

    title: str
    unit: str
    mode: Mode
    blocks: int
    rows: tuple[HeatRow, ...]
    reliability: Reliability
    reading: Reading | None = None
    label_a: str = "A"  # comparison mode: the side of the positive values
    label_b: str = "B"  # comparison mode: the side of the negative values
    notes: tuple[str, ...] = ()
    fixed_maximum: float | None = None  # single mode: the top of a measure with a known range
    _levels: tuple[tuple[int | None, ...], ...] = field(
        init=False, repr=False, compare=False, default=()
    )
    _legend: Legend = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.title.strip():
            raise InvalidHeatmapData("a map needs a title that says what it shows")
        if self.blocks < 1:
            raise InvalidHeatmapData("a map needs at least one block")
        if not self.rows:
            raise InvalidHeatmapData("a map needs at least one row of values")
        if self.reliability not in RELIABILITIES:
            raise InvalidHeatmapData(
                f"{self.reliability!r} is not a reliability label. Use one of: "
                f"{', '.join(RELIABILITIES)}"
            )
        seen: set[str | None] = set()
        self._check_fixed_maximum()
        for row in self.rows:
            self._check_row(row, seen)
        object.__setattr__(self, "_levels", self._compute_levels())
        object.__setattr__(self, "_legend", self._compute_legend())

    def _check_fixed_maximum(self) -> None:
        if self.fixed_maximum is None:
            return
        if self.mode is not Mode.SINGLE:
            raise InvalidHeatmapData(
                "a fixed scale applies to a single map only: a comparison is always symmetric "
                "around 0. Leave the fixed maximum out"
            )
        if not math.isfinite(self.fixed_maximum) or self.fixed_maximum <= 0:
            raise InvalidHeatmapData(
                f"the fixed maximum of the scale is {self.fixed_maximum!r}: give a finite "
                "number above 0, or leave it out for a scale up to the largest value"
            )

    def _check_row(self, row: HeatRow, seen: set[str | None]) -> None:
        name = "the row" if row.part is None else f"the row {row.part!r}"
        if row.part in seen:
            raise InvalidHeatmapData(f"the part {row.part!r} is in the map twice. Join the rows")
        seen.add(row.part)
        if len(row.values) != self.blocks:
            raise InvalidHeatmapData(
                f"{name} has {len(row.values)} values for {self.blocks} blocks. Give one value "
                "per block, None where there is none"
            )
        for block, value in enumerate(row.values):
            if value is not None:
                _check_value(value, f"{name}, block {block}", self.mode)

    def _largest(self) -> float | None:
        values = (v for row in self.rows for v in row.values)
        return largest(values, signed=self.mode is Mode.COMPARISON)

    def _top(self, largest_value: float) -> float:
        return largest_value if self.fixed_maximum is None else self.fixed_maximum

    def _compute_levels(self) -> tuple[tuple[int | None, ...], ...]:
        data_maximum = self._largest()
        top = self._top(data_maximum or 0.0)
        level = single_level if self.mode is Mode.SINGLE else diverging_level
        return tuple(
            tuple(None if v is None else (level(v, top) if top else 0) for v in row.values)
            for row in self.rows
        )

    def levels(self) -> tuple[tuple[int | None, ...], ...]:
        """The display level of every value, row by row (None for a block with no value),
        normalised over all the rows together so that the same level means the same value."""
        return self._levels

    def missing_blocks(self) -> tuple[int, ...]:
        """The blocks that have no value in any row."""
        return tuple(
            block
            for block in range(self.blocks)
            if all(row.values[block] is None for row in self.rows)
        )

    def _compute_legend(self) -> Legend:
        data_maximum = self._largest()
        top = self._top(data_maximum or 0.0)
        flags = (data_maximum == 0.0, data_maximum is not None)
        if self.mode is Mode.SINGLE:
            kind = ScaleKind.OPEN if self.fixed_maximum is None else ScaleKind.FIXED
            return Legend(self.mode, kind, 0.0, top, self.unit, LEVELS, None, None, *flags)
        return Legend(
            self.mode,
            ScaleKind.OPEN,
            -top,
            top,
            self.unit,
            DIVERGING_STEPS,
            self.label_b,
            self.label_a,
            *flags,
        )

    def legend(self) -> Legend:
        """The scale: its extremes, steps, kind and sides, as data."""
        return self._legend
