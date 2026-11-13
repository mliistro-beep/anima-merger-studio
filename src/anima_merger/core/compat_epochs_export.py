"""The JSON document of an epoch comparison (the one of `anima-merger compat --epochs --json`).

Plain JSON types only with `schema_version` (1) and `kind` "compat_epochs", built by the same
rules as `core.compat_export`: no time stamp and no folder name (an epoch is named by its file
name; the quoted path the core puts before some finding messages is replaced by the quoted file
name), the same inputs give the same bytes (`app_version` aside), a number that is not defined
or not finite is `null` so the file can be written with `allow_nan=False`, and texts are escaped
for lone surrogates. Epochs are referred to by their position in `epochs` (`position`, 0-based;
`number` is the 1-based one). `base` is null only when no base was given. A reliability is
`certain`, `probable` or `to_verify`. `thresholds` holds the
numbers the signals and the candidates are judged with (`THRESHOLD_NAMES`, by name of the constant
of `core.compat_epochs_thresholds`), so a report says what it was judged with; `limits` holds the
two counts that cut the lists (`LIMIT_NAMES`: candidates and growing blocks), which judge nothing.
"""

from typing import Any

import anima_merger
from anima_merger.core import compat_epochs_thresholds
from anima_merger.core.compat_epochs_types import (
    EpochBlockRow,
    EpochCandidate,
    EpochComponentRow,
    EpochRow,
    EpochSignal,
    EpochsReport,
    GrowingBlock,
)
from anima_merger.core.compat_export import finding_json, json_number, json_text, problem_json

SCHEMA_VERSION = 1
# The constants of `compat_epochs_thresholds`, named one by one: a new constant is exported only
# when it is put in one of these (a test fails until it is).
THRESHOLD_NAMES = (
    "GROWTH_LIMIT",
    "SAME_DIRECTION_COSINE",
    "CONCENTRATION_FACTOR",
    "STABLE_DIRECTION_COSINE",
    "SMALL_MOVEMENT",
    "FINAL_STRENGTH_BELOW",
)
LIMIT_NAMES = ("MAX_CANDIDATES", "TOP_GROWING_BLOCKS")


def _numbers(values: tuple[float, ...]) -> list[float | None]:
    return [json_number(value) for value in values]


def _epoch(row: EpochRow) -> dict[str, Any]:
    return {
        "position": row.position,
        "number": row.position + 1,
        "name": json_text(row.name),
        "epoch": row.epoch,
        "steps": row.steps,
        "norm": json_number(row.norm),
        "text_encoder_norm": json_number(row.text_encoder_norm),
        "growth": json_number(row.growth),
        "growth_unit": row.growth_unit,
        "movement": json_number(row.movement),
        "cosine_previous": json_number(row.cosine_previous),
        "cosine_final": json_number(row.cosine_final),
        "strength_equivalent_final": json_number(row.strength_equivalent_final),
        "relative_to_base": json_number(row.relative_to_base),
    }


def _block(row: EpochBlockRow) -> dict[str, Any]:
    return {"block": row.block, "norms": _numbers(row.norms), "shares": _numbers(row.shares)}


def _component(row: EpochComponentRow) -> dict[str, Any]:
    return {"component": json_text(row.component), "norms": _numbers(row.norms)}


def _growing(item: GrowingBlock) -> dict[str, Any]:
    return {
        "block": item.block,
        "ratio": json_number(item.ratio),
        "first_norm": json_number(item.first_norm),
        "last_norm": json_number(item.last_norm),
    }


def _signal(signal: EpochSignal) -> dict[str, Any]:
    return {
        "kind": signal.kind,
        "epochs": list(signal.epochs),
        "blocks": list(signal.blocks),
        "value": json_number(signal.value),
        "text": json_text(signal.text),
        "reliability": signal.reliability.value,
    }


def _candidate(item: EpochCandidate) -> dict[str, Any]:
    return {
        "position": item.position,
        "number": item.position + 1,
        "name": json_text(item.name),
        "epoch": item.epoch,
        "reason": json_text(item.reason),
        "suggested_strength": json_number(item.suggested_strength),
        "reliability": item.reliability.value,
    }


def _growth_unit(report: EpochsReport) -> str | None:
    return next((row.growth_unit for row in report.epochs if row.growth_unit), None)


def _constants(names: tuple[str, ...]) -> dict[str, float]:
    return {name: getattr(compat_epochs_thresholds, name) for name in names}


def epochs_document(report: EpochsReport) -> dict[str, object]:
    """The report as JSON-ready data."""
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "compat_epochs",
        "app_version": anima_merger.__version__,
        "target_blocks": report.target_blocks,
        "criterion": report.criterion,
        "growth_unit": _growth_unit(report),
        "modules_measured": report.modules_measured,
        "base": {"given": True} if report.base_given else None,
        "epochs": [_epoch(row) for row in report.epochs],
        "blocks": [_block(row) for row in report.blocks],
        "components": [_component(row) for row in report.components],
        "top_growing": [_growing(item) for item in report.top_growing],
        "signals": [_signal(signal) for signal in report.signals],
        "candidates": [_candidate(item) for item in report.candidates],
        "candidates_note": json_text(report.candidates_note),
        "advice": json_text(report.advice),
        "findings": [finding_json(finding) for finding in report.findings],
        "problems": [problem_json(problem) for problem in report.problems],
        "thresholds": _constants(THRESHOLD_NAMES),
        "limits": _constants(LIMIT_NAMES),
    }
