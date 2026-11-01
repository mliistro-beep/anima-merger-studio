"""The tables of a block map run: one row per file, the group statistics, the skipped files.

Every table is CSV (UTF-8, comma, `\\r\\n`) written by the shared safe writer: a temporary file
published when complete, nothing overwritten without `overwrite`, and never a LoRA or the labels
file (see `protected_files`). Numbers are written with 10 significant digits (`.10g`).

Per-file columns: path, folder, type, note, epoch, file_format, rank_min and
rank_max (the smallest and largest rank of the whole file, text encoder included), dit_rank_max
(the largest rank of the DiT modules, the one the `rank` group uses; empty without DiT modules),
dit_norm, text_encoder_norm, extra_share, the 4 component shares (`component_<name>`), the block
shares (`block_NN`), one share per cell (`bNN_<component>`) and, when hashes are given, `sha256`.
A file name that is not valid UTF-8 is written with `\\xNN` escapes for its bad bytes (every cell of
every table goes through `escape_surrogates`), and a `note` that starts with `=`, `+`, `-` or `@`
gets a leading `'` in the per-file table, so a spreadsheet does not read it as a formula (the
labels file itself is unchanged).
Groups (long format): group_kind, group, n, view (cell, block, component, extra), key, mean,
median, p25, p75. Skipped: path, reason, message.
"""

import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

from anima_merger.core.arch import lora_generation
from anima_merger.core.blockmap.groups import UNLABELED, GroupsReport, Stats
from anima_merger.core.blockmap.labels import LoraLabels, label_for
from anima_merger.core.blockmap.model import COMPONENTS, CellKey, LoraBlockMap
from anima_merger.core.blockmap.result import BlockMapResult, SkippedFile
from anima_merger.core.escape import escape_surrogates
from anima_merger.core.safe_write import write_csv_rows

_FIXED_COLUMNS = (
    "path",
    "folder",
    "type",
    "note",
    "epoch",
    "file_format",
    "rank_min",
    "rank_max",
    "dit_rank_max",
    "dit_norm",
    "text_encoder_norm",
    "extra_share",
)
_GROUP_COLUMNS = ("group_kind", "group", "n", "view", "key", "mean", "median", "p25", "p75")
_SKIPPED_COLUMNS = ("path", "reason", "message")
_FORMULA_STARTS = ("=", "+", "-", "@")


def _note_cell(note: str) -> str:
    """A note as a cell: with a leading quote if a spreadsheet could read it as a formula."""
    return "'" + note if note.startswith(_FORMULA_STARTS) else note


def _escaped(rows: Iterable[Sequence[str]]) -> Iterator[list[str]]:
    """The rows with every cell safe to encode as UTF-8 (see `escape_surrogates`)."""
    for row in rows:
        yield [escape_surrogates(cell) for cell in row]


def _num(value: float) -> str:
    return format(value, ".10g")


def block_name(block: int) -> str:
    return f"block_{block:02d}"


def cell_name(key: CellKey) -> str:
    """`b05_mlp` for a main cell, the group name for an extra cell."""
    return key.group if key.group is not None else f"b{key.block:02d}_{key.component}"


def file_columns(block_count: int | None = None, *, with_hash: bool = False) -> tuple[str, ...]:
    """The header of the per-file table."""
    count = lora_generation().blocks if block_count is None else block_count
    columns = [
        *_FIXED_COLUMNS,
        *(f"component_{c}" for c in COMPONENTS),
        *(block_name(b) for b in range(count)),
        *(cell_name(CellKey.main(b, c)) for b in range(count) for c in COMPONENTS),
    ]
    return (*columns, "sha256") if with_hash else tuple(columns)


def _file_row(
    m: LoraBlockMap, labels: LoraLabels | None, count: int, hashes: Mapping[Path, str] | None
) -> list[str]:
    row = None if labels is None else label_for(labels, m.path)
    summary = m.by_component()
    blocks = m.by_block()
    cells = m.cells
    values = [
        str(m.path),
        str(m.path.parent),
        UNLABELED if row is None else row.type,
        "" if row is None else _note_cell(row.note),
        "" if m.epoch is None else str(m.epoch),
        m.file_format,
        str(m.rank_min),
        str(m.rank_max),
        "" if m.dit_rank_max is None else str(m.dit_rank_max),
        _num(m.dit_norm),
        _num(m.text_encoder_norm),
        _num(m.extra_share),
        *(_num(summary[c].share) for c in COMPONENTS),
        *(_num(blocks[b].share) for b in range(count)),
        *(
            _num(cells[key].share if (key := CellKey.main(b, c)) in cells else 0.0)
            for b in range(count)
            for c in COMPONENTS
        ),
    ]
    if hashes is not None:
        values.append(hashes[m.path])
    return values


def file_rows(
    maps: Iterable[LoraBlockMap],
    labels: LoraLabels | None,
    *,
    hashes: Mapping[Path, str] | None = None,
) -> Iterator[list[str]]:
    """The header, then one row per map. `hashes` must hold the path of every map if given."""
    count = lora_generation().blocks
    yield list(file_columns(count, with_hash=hashes is not None))
    for m in maps:
        yield _file_row(m, labels, count, hashes)


def _stat_row(kind: str, name: str, view: str, key: str, s: Stats) -> list[str]:
    return [kind, name, str(s.n), view, key, *(_num(v) for v in (s.mean, s.median, s.p25, s.p75))]


def group_rows(report: GroupsReport) -> Iterator[list[str]]:
    """The header, then for each group its cells, blocks, components and extra modules."""
    yield list(_GROUP_COLUMNS)
    for g in report.groups:
        for key, stats in g.cells.items():
            yield _stat_row(g.kind, g.name, "cell", cell_name(key), stats)
        for block, stats in enumerate(g.blocks):
            yield _stat_row(g.kind, g.name, "block", block_name(block), stats)
        for component, stats in g.components.items():
            yield _stat_row(g.kind, g.name, "component", component, stats)
        yield _stat_row(g.kind, g.name, "extra", "extra", g.extra)


def skipped_rows(skipped: Iterable[SkippedFile]) -> Iterator[list[str]]:
    yield list(_SKIPPED_COLUMNS)
    for item in skipped:
        yield [str(item.path), item.reason.value, item.message]


def protected_files(result: BlockMapResult, labels: LoraLabels | None) -> tuple[Path, ...]:
    """The files no output may overwrite: every LoRA that was read and the labels file."""
    paths = [m.path for m in result.maps] + [s.path for s in result.skipped]
    if labels is not None:
        paths.append(labels.source)
    return tuple(paths)


def write_file_table(
    maps: Sequence[LoraBlockMap],
    dest: str | os.PathLike[str],
    *,
    labels: LoraLabels | None,
    hashes: Mapping[Path, str] | None = None,
    overwrite: bool = False,
    protected: Iterable[Path] = (),
) -> Path:
    """Write the per-file table; the maps and the labels file are protected as well."""
    guard = [*protected, *(m.path for m in maps), *([labels.source] if labels else [])]
    return write_csv_rows(
        _escaped(file_rows(maps, labels, hashes=hashes)), dest, overwrite=overwrite, protected=guard
    )


def write_group_table(
    report: GroupsReport,
    dest: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    protected: Iterable[Path] = (),
) -> Path:
    """Write the group statistics; pass `protected_files(...)` as `protected`."""
    return write_csv_rows(
        _escaped(group_rows(report)), dest, overwrite=overwrite, protected=protected
    )


def write_skipped_table(
    skipped: Sequence[SkippedFile],
    dest: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    protected: Iterable[Path] = (),
) -> Path:
    """Write the skipped files; they are protected, like the other `protected` files."""
    guard = [*protected, *(s.path for s in skipped)]
    return write_csv_rows(
        _escaped(skipped_rows(skipped)), dest, overwrite=overwrite, protected=guard
    )
