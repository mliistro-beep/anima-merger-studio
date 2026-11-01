"""Groups of block maps and their statistics.

The statistical unit is the FOLDER (a training run), not the file: the epoch files of a folder
are averaged cell by cell into one unit, so a run that saved ten epochs weighs as much as one
that saved a single file. A folder whose files have two different types is two units (the unit
key is (folder, type)). Files with no label have the type "unlabeled". Maps whose DiT update is
exactly zero (`is_null`) carry no information: they are left out and listed separately.

Groups: by `type`; by `format` (file format plus which parts the LoRA has: adaln, extra modules,
text encoder, for example `kohya+adaln+te`); by `rank` (the largest rank of the DiT modules,
exact; the rank of the text encoder part does not count).
A folder is a unit of every group its files belong to. The artist `note` is not a group.

For every cell of a group (and for the by-block, by-component and extra-modules views) the
statistics are over its units: n, mean, median and the 25th and 75th percentiles, computed with
linear interpolation between the closest ranks (numpy's default method). A unit that has no
module in a cell counts as share 0 there, so n is the number of units of the group everywhere.
"""

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from anima_merger.core.arch import Component
from anima_merger.core.blockmap.errors import BlockMapError
from anima_merger.core.blockmap.labels import LABEL_TYPES, LoraLabels, label_for
from anima_merger.core.blockmap.model import COMPONENTS, CellKey, LoraBlockMap

UNLABELED = "unlabeled"
TYPE_ORDER: tuple[str, ...] = (*LABEL_TYPES, UNLABELED)
_Q25, _Q50, _Q75 = 0.25, 0.5, 0.75


def quantile(values: Sequence[float], q: float) -> float:
    """The q-quantile (0 to 1) by linear interpolation between ranks, like numpy's default."""
    if not values or not 0.0 <= q <= 1.0:
        raise BlockMapError(
            f"a quantile needs at least one value and a q between 0 and 1, not {len(values)} "
            f"values and q={q}. This is a bug of the program: please report it"
        )
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@dataclass(frozen=True)
class Stats:
    """Summary of the values of one cell (or view) over the units of a group."""

    n: int
    mean: float
    median: float
    p25: float
    p75: float


def stats_of(values: Sequence[float]) -> Stats:
    return Stats(
        n=len(values),
        mean=math.fsum(values) / len(values),
        median=quantile(values, _Q50),
        p25=quantile(values, _Q25),
        p75=quantile(values, _Q75),
    )


@dataclass(frozen=True)
class GroupStats:
    """One group: `kind` is type, format or rank; `n` units made of `files` files."""

    kind: str
    name: str
    n: int
    files: int
    cells: Mapping[CellKey, Stats]  # layout order, then extra groups by name
    blocks: tuple[Stats, ...]  # one per block, components added
    components: Mapping[Component, Stats]  # one per component, blocks added
    extra: Stats  # the modules outside the main blocks


@dataclass(frozen=True)
class GroupsReport:
    groups: tuple[GroupStats, ...]
    null_maps: tuple[Path, ...]  # excluded: the DiT update is exactly zero
    units: int  # distinct (folder, type) units over all the maps that were used


@dataclass(frozen=True)
class _Unit:
    shares: Mapping[CellKey, float]
    files: int


Typed = tuple[LoraBlockMap, str]


def _format_name(m: LoraBlockMap) -> str:
    parts: list[str] = [m.file_format]
    parts += ["adaln"] if m.has_adaln else []
    parts += ["extra"] if m.has_extra_modules else []
    parts += ["te"] if m.has_text_encoder else []
    return "+".join(parts)


def _type_order(name: str) -> tuple[int, str]:
    return (TYPE_ORDER.index(name) if name in TYPE_ORDER else len(TYPE_ORDER), name)


# kind, group name of a (map, type), sort key of the names
_KINDS: tuple[tuple[str, Callable[[LoraBlockMap, str], str], Callable[[str], object]], ...] = (
    ("type", lambda m, t: t, _type_order),
    ("format", lambda m, t: _format_name(m), str),
    ("rank", lambda m, t: str(m.grouping_rank), int),
)


def _units(members: Sequence[Typed]) -> list[_Unit]:
    """Average the files of each (folder, type) cell by cell."""
    by_unit: dict[tuple[Path, str], list[LoraBlockMap]] = defaultdict(list)
    for m, type_name in members:
        by_unit[(m.path.parent, type_name)].append(m)
    units = []
    for maps in by_unit.values():
        keys = {key for m in maps for key in m.cells}
        shares = {
            key: math.fsum(m.cells[key].share if key in m.cells else 0.0 for m in maps) / len(maps)
            for key in keys
        }
        units.append(_Unit(MappingProxyType(shares), len(maps)))
    return units


def _group_stats(kind: str, name: str, members: Sequence[Typed], block_count: int) -> GroupStats:
    units = _units(members)
    extra_keys = sorted(
        {key for u in units for key in u.shares if key.is_extra}, key=lambda k: k.group or ""
    )
    main_keys = [CellKey.main(b, c) for b in range(block_count) for c in COMPONENTS]

    def over_units(keys: Sequence[CellKey]) -> Stats:
        return stats_of([math.fsum(u.shares.get(key, 0.0) for key in keys) for u in units])

    return GroupStats(
        kind=kind,
        name=name,
        n=len(units),
        files=sum(u.files for u in units),
        cells=MappingProxyType({key: over_units([key]) for key in (*main_keys, *extra_keys)}),
        blocks=tuple(
            over_units([CellKey.main(b, c) for c in COMPONENTS]) for b in range(block_count)
        ),
        components=MappingProxyType(
            {c: over_units([CellKey.main(b, c) for b in range(block_count)]) for c in COMPONENTS}
        ),
        extra=over_units(extra_keys),
    )


def group_typed(typed: Sequence[Typed]) -> GroupsReport:
    """Groups and statistics of maps whose type (a label type or `unlabeled`) is given."""
    used = [(m, t) for m, t in typed if not m.is_null]
    null_maps = tuple(sorted(m.path for m, _ in typed if m.is_null))
    block_count = max((m.block_count for m, _ in used), default=0)
    groups: list[GroupStats] = []
    for kind, name_of, order in _KINDS:
        buckets: dict[str, list[Typed]] = defaultdict(list)
        for m, t in used:
            buckets[name_of(m, t)].append((m, t))
        groups += [
            _group_stats(kind, name, buckets[name], block_count)
            for name in sorted(buckets, key=order)  # type: ignore[arg-type]
        ]
    units = len({(m.path.parent, t) for m, t in used})
    return GroupsReport(tuple(groups), null_maps, units)


def group_maps(maps: Sequence[LoraBlockMap], labels: LoraLabels | None) -> GroupsReport:
    """Groups and statistics of `maps`; the type of each comes from `labels` (or `unlabeled`)."""
    typed = []
    for m in maps:
        row = None if labels is None else label_for(labels, m.path)
        typed.append((m, UNLABELED if row is None else row.type))
    return group_typed(typed)
