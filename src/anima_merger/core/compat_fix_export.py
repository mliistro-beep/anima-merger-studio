"""The JSON document of a conflict fix (the one of `anima-merger compat-fix --json`).

Plain JSON types only (dict, list, str, int, float, bool, None) with `schema_version` (1) and
`kind` "compat_fix", built like the document of the compatibility check (`core.compat_export`,
whose helpers it uses): no time stamp, no folder name (files are named by file name only), the same
inputs give the same bytes (`app_version` aside), a number that is not defined or not finite is
`null`. `mode` is "run" (a LoRA was written: `file` and `size_bytes` are its name and its size) or
"check" (nothing was written: `file` is null and `size_bytes` is the estimate). `report` holds
everything of `LoraFixReport`: the pair before and after in `total`, `by_block` and `by_component`
(`before` and `after` are the measures of `compat`, `remaining` the share of the fixed LoRA that is
left), the counts, the problems (at most `MAX_JSON_PROBLEMS`; `problems_total` is the real
count), the findings with their reliability and the note on what is certain. `recipe` is the
recipe stored in the file (schema 5), as data.
"""

import json
from typing import Any

import anima_merger
from anima_merger.core.compat_export import (
    finding_json,
    json_number,
    json_text,
    measures_json,
    problems_fields,
)
from anima_merger.core.compat_fix_types import (
    FixCell,
    FixCounts,
    LoraFixCheck,
    LoraFixReport,
    LoraFixResult,
)
from anima_merger.core.recipe_lora_fix import LoraFixRecipe

SCHEMA_VERSION = 1


def _cell(cell: FixCell) -> dict[str, Any]:
    return {
        "before": measures_json(cell.before),
        "after": measures_json(cell.after),
        "energy_before": json_number(cell.energy_before),
        "energy_after": json_number(cell.energy_after),
        "remaining": json_number(cell.remaining),
    }


def _counts(counts: FixCounts) -> dict[str, int]:
    return {
        "corrected": counts.corrected,
        "copied_only_fixed": counts.copied_only_fixed,
        "copied_text_encoder": counts.copied_text_encoder,
        "copied_outside_blocks": counts.copied_outside_blocks,
        "copied_no_update": counts.copied_no_update,
        "copied_amount_zero": counts.copied_amount_zero,
        "left_out_problem": counts.left_out_problem,
        "total": counts.total,
    }


def _report(report: LoraFixReport) -> dict[str, Any]:
    return {
        "target_blocks": report.target_blocks,
        "reference": json_text(report.reference_name),
        "fix": json_text(report.fix_name),
        "amount": json_number(report.amount),
        "directions": report.directions,
        "side": report.side,
        "blocks": None if report.blocks is None else list(report.blocks),
        "precision": report.precision,
        "changed": report.changed,
        "total": _cell(report.total),
        "by_block": [{"block": row.block, "cell": _cell(row.cell)} for row in report.by_block],
        "by_component": [
            {"component": json_text(row.component), "cell": _cell(row.cell)}
            for row in report.by_component
        ],
        "low_blocks": list(report.low_blocks),
        "counts": _counts(report.counts),
        **problems_fields(report.problems),
        "findings": [finding_json(finding) for finding in report.findings],
        "reliability_note": json_text(report.reliability_note),
        "input_share": json_number(report.input_share),
        "input_chance": json_number(report.input_chance),
    }


def _document(
    report: LoraFixReport, recipe: LoraFixRecipe, mode: str, file: str | None, size: int
) -> dict[str, object]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "compat_fix",
        "app_version": anima_merger.__version__,
        "mode": mode,
        "file": None if file is None else json_text(file),
        "size_bytes": size,
        "report": _report(report),
        "recipe": json.loads(recipe.to_json()),
    }


def fix_result_document(result: LoraFixResult) -> dict[str, object]:
    """The document of a fix that wrote a LoRA."""
    return _document(result.report, result.recipe, "run", result.path.name, result.size_bytes)


def fix_check_document(check: LoraFixCheck) -> dict[str, object]:
    """The document of a dry run: nothing was written."""
    return _document(check.report, check.recipe, "check", None, check.estimated_bytes)
