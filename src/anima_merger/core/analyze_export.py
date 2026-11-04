"""JSON and CSV files of an analysis or a comparison.

Documents are plain data with `schema_version` (1) and a `kind`. They hold no time stamp and no
folder name (files are named by their file name only), so the same inputs always give the same
bytes; `app_version` is the one thing that changes with the program. Keys are sorted, numbers are
exact (float repr), an undefined number (a cosine with a norm of 0) is `null`, and NaN never
appears (`allow_nan=False`). Text from the files was already escaped and shortened by the
analysis; file names are escaped here (`escape_surrogates`).

CSV files are long tables, one row per thing measured, UTF-8, comma separated. A cell of text that
starts with `=`, `+`, `-`, `@`, tab or carriage return gets a leading `'`, so a spreadsheet does
not read it as a formula (numbers are never touched; an undefined number is an empty cell).

Both writers create a new file only: an existing file is refused (nothing in this module can
overwrite a file, so the model that was analysed cannot be overwritten either).
"""

import json
import os
from pathlib import Path
from typing import Any

import anima_merger
from anima_merger.core.analyze_compare_types import (
    Comparison,
    ComponentDistance,
    DistanceStats,
)
from anima_merger.core.analyze_types import CheckpointAnalysis, MetaItem, NameList
from anima_merger.core.escape import escape_surrogates
from anima_merger.core.safe_write import check_destination, write_csv_rows, write_text_file

SCHEMA_VERSION = 1
JSON_SUFFIX = ".json"
CSV_SUFFIX = ".csv"
_INDENT = 2
_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")

ANALYSIS_COLUMNS: tuple[str, ...] = (
    "file",
    "row_type",
    "name",
    "block",
    "tensors",
    "parameters",
    "l2_norm",
)
COMPARISON_COLUMNS: tuple[str, ...] = (
    "file_a",
    "file_b",
    "swapped",
    "level",
    "name",
    "block",
    "source_block",
    "component",
    "tensors",
    "parameters",
    "identical",
    "delta_norm",
    "a_norm",
    "b_norm",
    "relative",
    "cosine",
    "side",
    "reason",
)


def _names(items: NameList) -> dict[str, Any]:
    return {"total": items.total, "shown": list(items.shown)}


def _meta(total: int, items: tuple[MetaItem, ...]) -> dict[str, Any]:
    return {"total": total, "items": [{"key": i.key, "value": i.value} for i in items]}


def analysis_document(analysis: CheckpointAnalysis) -> dict[str, object]:
    """The analysis as JSON-ready data."""
    metadata = analysis.metadata
    rejection = analysis.rejection
    scan = analysis.scan
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "checkpoint_analysis",
        "app_version": anima_merger.__version__,
        "file": {
            "name": escape_surrogates(analysis.file_name),
            "size_bytes": analysis.size_bytes,
            "tensor_count": analysis.tensor_count,
            "parameter_count": analysis.parameter_count,
        },
        "structure": {
            "generation": analysis.generation,
            "block_count": analysis.block_count,
            "variant": analysis.variant,
            "prefix": analysis.prefix,
            "rejection": None
            if rejection is None
            else {"error_type": rejection.error_type, "message": rejection.message},
            "missing_keys": _names(analysis.missing_keys),
            "extra_keys": _names(analysis.extra_keys),
        },
        "dtypes": [
            {"dtype": d.dtype, "tensors": d.tensors, "parameters": d.parameters}
            for d in analysis.dtypes
        ],
        "mixed_float_dtypes": analysis.mixed_float_dtypes,
        "groups": [
            {"group": g.group, "tensors": g.tensors, "parameters": g.parameters}
            for g in analysis.groups
        ],
        "metadata": {
            "recipe": None if metadata.recipe is None else json.loads(metadata.recipe.to_json()),
            "recipe_problem": metadata.recipe_problem,
            "training": _meta(metadata.training_total, metadata.training),
            "others": _meta(metadata.others_total, metadata.others),
        },
        "integrity": None
        if scan is None
        else {
            "tensors_read": scan.tensors_read,
            "tensors_skipped": scan.tensors_skipped,
            "non_finite": _names(scan.non_finite),
            "nan_values": scan.nan_values,
            "inf_values": scan.inf_values,
            "too_large": _names(scan.too_large),
            "too_large_values": scan.too_large_values,
            "zero": _names(scan.zero),
        },
        "norms": None
        if scan is None
        else [
            {
                "label": n.label,
                "block": n.block,
                "tensors": n.tensors,
                "parameters": n.parameters,
                "l2_norm": n.l2_norm,
            }
            for n in scan.norms
        ],
    }


def _stats(stats: DistanceStats | None) -> dict[str, Any] | None:
    if stats is None:
        return None
    return {
        "tensors": stats.tensors,
        "parameters": stats.parameters,
        "identical": stats.identical,
        "delta_norm": stats.delta_norm,
        "a_norm": stats.a_norm,
        "b_norm": stats.b_norm,
        "relative": stats.relative,
        "cosine": stats.cosine,
    }


def _components(items: tuple[ComponentDistance, ...]) -> list[dict[str, Any]]:
    return [{"component": c.component, "stats": _stats(c.stats)} for c in items]


def comparison_document(comparison: Comparison) -> dict[str, object]:
    """The comparison as JSON-ready data."""
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "checkpoint_comparison",
        "app_version": anima_merger.__version__,
        "files": {
            "a": escape_surrogates(comparison.name_a),
            "b": escape_surrogates(comparison.name_b),
            "swapped": comparison.swapped,
        },
        "a": {"generation": comparison.generation_a, "block_count": comparison.blocks_a},
        "b": {"generation": comparison.generation_b, "block_count": comparison.blocks_b},
        "main_blocks": _stats(comparison.main_blocks),
        "extras": _stats(comparison.extras),
        "blocks": [
            {
                "block": b.block,
                "source_block": b.source_block,
                "stats": _stats(b.stats),
                "components": _components(b.components),
            }
            for b in comparison.blocks
        ],
        "components": _components(comparison.components),
        "groups": [{"group": g.group, "stats": _stats(g.stats)} for g in comparison.groups],
        "unmatched": [
            {
                "side": u.side,
                "group": u.group,
                "reason": u.reason,
                "tensors": u.tensors,
                "parameters": u.parameters,
            }
            for u in comparison.unmatched
        ],
    }


def _text(value: str) -> str:
    value = escape_surrogates(value)
    return "'" + value if value.startswith(_FORMULA_STARTS) else value


def _num(value: float | int | None) -> str:
    return "" if value is None else repr(value)


def analysis_rows(analysis: CheckpointAnalysis) -> list[list[str]]:
    """The rows of the analysis table: the groups, then (if read) the norm of each part."""
    name = _text(analysis.file_name)
    rows = [
        [name, "group", g.group, "", _num(g.tensors), _num(g.parameters), ""]
        for g in analysis.groups
    ]
    if analysis.scan is not None:
        rows += [
            [
                name,
                "norm",
                n.label,
                _num(n.block),
                _num(n.tensors),
                _num(n.parameters),
                _num(n.l2_norm),
            ]
            for n in analysis.scan.norms
        ]
    return rows


def _stat_cells(stats: DistanceStats | None) -> list[str]:
    """tensors, parameters, identical, delta_norm, a_norm, b_norm, relative, cosine."""
    if stats is None:
        return [""] * 8
    numbers = (
        stats.tensors,
        stats.parameters,
        stats.identical,
        stats.delta_norm,
        stats.a_norm,
        stats.b_norm,
        stats.relative,
        stats.cosine,
    )
    return [_num(value) for value in numbers]


def comparison_rows(comparison: Comparison) -> list[list[str]]:
    """One row per thing measured, tagged by `level`."""
    files = [
        _text(comparison.name_a),
        _text(comparison.name_b),
        "true" if comparison.swapped else "false",
    ]

    def row(
        level: str,
        name: str = "",
        block: int | None = None,
        source: int | None = None,
        component: str = "",
        stats: DistanceStats | None = None,
    ) -> list[str]:
        head = [*files, level, name, _num(block), _num(source), component]
        return [*head, *_stat_cells(stats), "", ""]

    rows = [
        row("main_blocks", stats=comparison.main_blocks),
        row("extras", stats=comparison.extras),
    ]
    for b in comparison.blocks:
        name = f"blocks.{b.block}"
        rows.append(row("block", name, b.block, b.source_block, stats=b.stats))
        rows += [
            row("block_component", name, b.block, b.source_block, c.component, c.stats)
            for c in b.components
        ]
    rows += [row("component", component=c.component, stats=c.stats) for c in comparison.components]
    rows += [row("group", g.group, stats=g.stats) for g in comparison.groups]
    for u in comparison.unmatched:
        cells = [_num(u.tensors), _num(u.parameters), *[""] * 6, u.side, u.reason]
        rows.append([*files, "unmatched", u.group, "", "", "", *cells])
    return rows


def check_json_destination(dest: str | os.PathLike[str]) -> Path:
    """The path for a JSON file if it may be written (a new file ending in .json), else
    SafeWriteError."""
    return check_destination(dest, overwrite=False, suffix=JSON_SUFFIX)


def check_csv_destination(dest: str | os.PathLike[str]) -> Path:
    """The path for a CSV file if it may be written (a new file ending in .csv), else
    SafeWriteError."""
    return check_destination(dest, overwrite=False, suffix=CSV_SUFFIX)


def write_json(document: dict[str, object], dest: str | os.PathLike[str]) -> Path:
    """Write the document as JSON (sorted keys, two-space indent) to a new file."""
    text = json.dumps(document, indent=_INDENT, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return write_text_file(text + "\n", dest, suffix=JSON_SUFFIX, overwrite=False)


def write_csv(
    columns: tuple[str, ...], rows: list[list[str]], dest: str | os.PathLike[str]
) -> Path:
    """Write the header and the rows to a new CSV file."""
    return write_csv_rows([list(columns), *rows], dest, overwrite=False, protected=())


def write_analysis_csv(analysis: CheckpointAnalysis, dest: str | os.PathLike[str]) -> Path:
    return write_csv(ANALYSIS_COLUMNS, analysis_rows(analysis), dest)


def write_comparison_csv(comparison: Comparison, dest: str | os.PathLike[str]) -> Path:
    return write_csv(COMPARISON_COLUMNS, comparison_rows(comparison), dest)
