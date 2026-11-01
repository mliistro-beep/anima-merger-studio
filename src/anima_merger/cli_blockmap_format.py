"""The text the `blockmap` command prints, built as plain strings (no printing, no I/O).

This module must stay light: it is imported by a command that already loads torch, but its tests
(and anything that only formats) must not pay for it, so the block map types are imported for
type checking only. Everything that comes from files (paths, group names, messages) goes through
`safe_text`.
"""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, get_args

from anima_merger.cli_format import left_out_lines, safe_text
from anima_merger.core.arch import Component

if TYPE_CHECKING:
    from anima_merger.core.blockmap import (
        BlockMapResult,
        GroupsReport,
        GroupStats,
        LabelUsage,
    )

TOP_BLOCKS = 3
_INDENT = "  "
_COLUMN_GAP = "  "
_COMPONENTS: tuple[str, ...] = get_args(Component)  # layout order of a block
_COMPONENT_HEADERS = {"self_attn": "self", "cross_attn": "cross", "mlp": "mlp", "adaln": "adaln"}
_FIXED_HEADERS = ("kind", "group", "n")
_LAST_HEADER = "top blocks"
_PERCENT = 100

NO_MAPS = "No LoRA could be mapped."
TABLE_TITLE = "Median share of the update, by group (n = training folders)"
RELIABILITY = (
    "Reliability: probable. These numbers say where the LoRA changes the model, "
    "not what you will see in the image."
)
MEDIANS_NOTE = "Medians do not add up to 100%. Groups with few units are only indicative."
LARGER_LORA_NOTE = (
    "Caution (probable): a LoRA made for a larger generation that only touches the first 28 "
    "blocks cannot be told apart from a 28-block one, and its shares would land on the wrong "
    "block numbers. If you know a LoRA was trained on Anima-2.9B or 3.8B, leave it out."
)
_SKIPPED_INTRO = (
    "Skipped files: {count} (not 28-block Anima LoRA that could be read; each entry says why "
    "and what to do):"
)
_LABELS_NONE_HELP = (
    "No LoRA got a label: check the paths in the labels file (each one must be the absolute "
    "path of a folder that holds the LoRA, or of a folder above them)."
)
_LABELS_UNUSED_INTRO = (
    "Rows of the labels file that matched no LoRA (information, not an error: the labels file "
    "may list other folders than the ones you scanned):"
)
_NULL_INTRO = (
    "LoRA that change nothing in the DiT: {count} (their update to the transformer is exactly "
    "zero, so they say nothing about blocks and are left out of the groups):"
)


def top_blocks(group: "GroupStats", count: int = TOP_BLOCKS) -> tuple[int, ...]:
    """The blocks with the highest median share, highest first; a tie goes to the lower block.

    A block whose median share is 0 is not listed (most units do not change it), so there can be
    fewer than `count` blocks, or none.
    """
    changed = [b for b in range(len(group.blocks)) if group.blocks[b].median > 0]
    order = sorted(changed, key=lambda b: (-group.blocks[b].median, b))
    return tuple(order[:count])


def _percent(share: float) -> str:
    return f"{math.floor(share * _PERCENT + 0.5)}%"


def _group_cells(group: "GroupStats") -> list[str]:
    percents = [_percent(group.components[c].median) for c in _COMPONENTS]  # type: ignore[index]
    blocks = " ".join(str(b) for b in top_blocks(group))
    return [safe_text(group.kind), safe_text(group.name), str(group.n), *percents, blocks]


def group_table_lines(report: "GroupsReport") -> list[str]:
    """The header and one row per group; the columns adapt to the longest cell."""
    headers = [*_FIXED_HEADERS, *(_COMPONENT_HEADERS[c] for c in _COMPONENTS), _LAST_HEADER]
    rows = [headers, *(_group_cells(g) for g in report.groups)]
    widths = [max(len(row[i]) for row in rows) for i in range(len(headers))]
    left_aligned = {0, 1, len(headers) - 1}  # kind, group and the block list; numbers go right
    lines = []
    for row in rows:
        cells = [
            cell.ljust(width) if i in left_aligned else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        ]
        lines.append(_COLUMN_GAP.join(cells).rstrip())
    return lines


def _plural(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _first_lines(result: "BlockMapResult", report: "GroupsReport") -> list[str]:
    skipped = len(result.skipped)
    if not result.maps:
        return [NO_MAPS, f"{_plural(skipped, 'file', 'files')} skipped."]
    return [
        f"{len(result.maps)} LoRA mapped, {_plural(report.units, 'unit', 'units')}, "
        f"{skipped} skipped."
    ]


def _skipped_lines(result: "BlockMapResult") -> list[str]:
    if not result.skipped:
        return []
    lines = [_SKIPPED_INTRO.format(count=len(result.skipped))]
    for item in result.skipped:
        lines.append(_INDENT + safe_text(str(item.path)))
        lines.append(f"{_INDENT * 2}{item.reason.value}: {safe_text(item.message)}")
    return lines


def _null_lines(null_maps: Sequence[Path]) -> list[str]:
    if not null_maps:
        return []
    lines = [_NULL_INTRO.format(count=len(null_maps))]
    return lines + [_INDENT + safe_text(str(path)) for path in null_maps]


def _labels_lines(usage: "LabelUsage | None", mapped: int) -> list[str]:
    """The labels line and what follows from it; empty when no labels file was given."""
    if usage is None:
        return []
    unused = len(usage.unused_rows)
    line = f"Labels: {usage.labeled_files} LoRA labeled, {usage.unlabeled_files} not labeled"
    if unused:
        rows = "1 row" if unused == 1 else f"{unused} rows"
        line += f", {rows} of the labels file matched nothing"
    lines = [line if unused else line + "."]
    if usage.labeled_files == 0 and mapped:
        lines.append(_LABELS_NONE_HELP)
    if unused:
        lines.append(_LABELS_UNUSED_INTRO)
        lines += [_INDENT + safe_text(str(path)) for path in usage.unused_rows]
    return lines


def tables_written_line(out_dir: Path) -> str:
    """The line printed after the tables were written."""
    return f"Tables written to: {safe_text(str(out_dir))}"


def summary_lines(
    result: "BlockMapResult", report: "GroupsReport", label_usage: "LabelUsage | None" = None
) -> list[str]:
    """The terminal summary: counts, the labels line, the group table, and what was left out.

    `label_usage` is given only when a labels file was; the `Tables written to` line is
    `tables_written_line`, printed after the tables exist.
    """
    sections = [_first_lines(result, report), _labels_lines(label_usage, len(result.maps))]
    if report.groups:
        sections.append([TABLE_TITLE, *group_table_lines(report)])
        sections.append([RELIABILITY, MEDIANS_NOTE, LARGER_LORA_NOTE])
    sections.append(_skipped_lines(result))
    sections.append(_null_lines(report.null_maps))
    sections.append(left_out_lines(result.skipped_links, result.ignored, result.unreadable_folders))
    lines: list[str] = []
    for section in filter(None, sections):
        lines += ([""] if lines else []) + section
    return lines
