"""The JSON document of a compatibility report (the one of `anima-merger compat --json`).

Plain JSON types only (dict, list, str, int, float, bool, None) with `schema_version` (1) and
`kind` "compat". Like the analysis documents it holds no time stamp and no folder name (a LoRA is
named by its file name; the quoted path the core puts before some finding messages is replaced by
the quoted file name), and the same inputs give the same bytes (`app_version` aside). A number
that is not defined (a cosine with no energy) or not finite is `null`, so the file can be written
with `allow_nan=False`. `base` is null only when no base was given. LoRAs are referred to by their
position in `loras` (`a`, `b`, `lora`, `other`, 0-based; `number_a` and `number_b` are the 1-based
ones; `other` is -1 for all the others). Lights are `green`, `yellow` or `red`, or `null` where a
block is not judged; a reliability is `certain`, `probable` or `to_verify`. `problems` lists at
most `MAX_JSON_PROBLEMS` modules and `problems_total` is the real count. Names and texts are
escaped for lone surrogates (`escape_surrogates`) so the file can always be saved as UTF-8.
"""

import math
import re
from collections.abc import Sequence
from typing import Any

import anima_merger
from anima_merger.core.compat_types import (
    BlockRow,
    Combined,
    CombinedBlock,
    CompatReport,
    ComponentRow,
    Light,
    LoraFacts,
    ModuleProblem,
    PairMeasures,
    PairResult,
    Reason,
    Suggestion,
)
from anima_merger.core.escape import escape_surrogates
from anima_merger.core.safety_types import Finding

SCHEMA_VERSION = 1
# The most module problems a document lists; `problems_total` holds the real count. A damaged file
# can have a problem in every module, and the file must stay small enough to open. The strings of
# a problem are bounded already: the file name is shortened (`shown_name`), the module is a
# recognized module path and the text is escaped and cut by the core (`_MAX_PROBLEM_CHARS`).
MAX_JSON_PROBLEMS = 1000
_PATH_PREFIX = re.compile(r"""^(?P<q>['"])(?P<path>(?:(?!(?P=q))[^\\]|\\.)*)(?P=q): """)


def json_number(value: float | None) -> float | None:
    """A float as it goes to JSON: None for a number that is not defined or not finite."""
    return value if value is not None and math.isfinite(value) else None


def json_text(text: str) -> str:
    return escape_surrogates(text)


def _light(light: Light | None) -> str | None:
    return None if light is None else light.value


def _lora(facts: LoraFacts) -> dict[str, Any]:
    return {
        "index": facts.index,
        "name": json_text(facts.name),
        "made_for_blocks": facts.made_for_blocks,
        "remapped": facts.remapped,
        "strength": json_number(facts.strength),
        "dit_modules": facts.dit_modules,
        "dit_energy": json_number(facts.dit_energy),
        "dit_norm": json_number(facts.dit_norm),
        "text_encoder_modules": facts.text_encoder_modules,
        "text_encoder_energy": json_number(facts.text_encoder_energy),
        "kv_energy": json_number(facts.kv_energy),
        "kv_share": json_number(facts.kv_share),
        "adaln_modules": facts.adaln_modules,
        "adaln_energy": json_number(facts.adaln_energy),
        "adaln_share": json_number(facts.adaln_share),
        "likely_triggers": [json_text(word) for word in facts.likely_triggers],
    }


def measures_json(m: PairMeasures) -> dict[str, Any]:
    return {
        "modules": m.modules,
        "norm_a": json_number(m.norm_a),
        "norm_b": json_number(m.norm_b),
        "cosine": json_number(m.cosine),
        "overlap": json_number(m.overlap),
        "chance": json_number(m.chance),
        "overlap_adjusted": json_number(m.overlap_adjusted),
        "strength_ratio": json_number(m.strength_ratio),
    }


def _block(row: BlockRow) -> dict[str, Any]:
    return {
        "block": row.block,
        "share_a": json_number(row.share_a),
        "share_b": json_number(row.share_b),
        "significant": row.significant,
        "measures": measures_json(row.measures),
        "cosine_light": _light(row.cosine_light),
        "overlap_light": _light(row.overlap_light),
        "strength_light": _light(row.strength_light),
    }


def _component(row: ComponentRow) -> dict[str, Any]:
    return {"component": row.component, "measures": measures_json(row.measures)}


def _reason(reason: Reason) -> dict[str, Any]:
    return {
        "pair": None if reason.pair is None else list(reason.pair),
        "measure": reason.measure,
        "light": reason.light.value,
        "value": json_number(reason.value),
        "blocks": list(reason.blocks),
        "text": json_text(reason.text),
    }


def _pair(pair: PairResult, report: CompatReport) -> dict[str, Any]:
    return {
        "a": pair.a,
        "b": pair.b,
        "number_a": pair.a + 1,
        "number_b": pair.b + 1,
        "strength_a": json_number(report.loras[pair.a].strength),
        "strength_b": json_number(report.loras[pair.b].strength),
        "name_a": json_text(pair.name_a),
        "name_b": json_text(pair.name_b),
        "total": measures_json(pair.total),
        "total_lights": {
            "cosine": _light(pair.total_cosine_light),
            "overlap": _light(pair.total_overlap_light),
            "strength": _light(pair.total_strength_light),
        },
        "blocks": [_block(row) for row in pair.blocks],
        "components": [_component(row) for row in pair.components],
        "prompt": {
            "share_a": json_number(pair.prompt.share_a),
            "share_b": json_number(pair.prompt.share_b),
            "measures": measures_json(pair.prompt.measures),
        },
        "text_encoder": None if pair.text_encoder is None else measures_json(pair.text_encoder),
        "modules_only_a": pair.modules_only_a,
        "modules_only_b": pair.modules_only_b,
        "light": pair.light.value,
        "reasons": [_reason(reason) for reason in pair.reasons],
        "verdict": json_text(pair.verdict),
    }


def _combined_block(row: CombinedBlock) -> dict[str, Any]:
    return {
        "block": row.block,
        "strength_ratio": json_number(row.strength_ratio),
        "relative_to_touched_base": json_number(row.relative_to_touched_base),
        "light": _light(row.light),
    }


def _combined(total: Combined) -> dict[str, Any]:
    return {
        "strength_ratio": json_number(total.strength_ratio),
        "total_light": _light(total.total_light),
        "light": total.light.value,
        "blocks": [_combined_block(row) for row in total.blocks],
    }


def _base(report: CompatReport) -> dict[str, Any] | None:
    """None only when no base was given; else an object (with nulls if nothing was readable)."""
    if not report.base_given:
        return None
    total = report.combined
    return {
        "given": True,
        "relative_to_touched_base": json_number(total.relative_to_touched_base),
        "base_norm": json_number(total.base_norm),
        "unread_modules": total.base_unread_modules,
    }


def _suggestion(item: Suggestion) -> dict[str, Any]:
    return {
        "kind": item.kind,
        "lora": item.lora,
        "other": item.other,
        "text": json_text(item.text),
        "reliability": item.reliability.value,
        "strength": json_number(item.strength),
        "blocks": list(item.blocks),
        "weights_text": None if item.weights_text is None else json_text(item.weights_text),
    }


def _file_name_only(text: str) -> str:
    """`text` with the quoted path the core puts before a message (`'/a/b.safetensors': ...`)
    replaced by the quoted file name (`'b.safetensors': ...`): the document names files by file
    name only, and the message keeps saying which LoRA it is about."""
    found = _PATH_PREFIX.match(text)
    if found is None:
        return text
    quote = found["q"]
    name = found["path"].rsplit("/", 1)[-1]
    return f"{quote}{name}{quote}: {text[found.end() :]}"


def finding_json(finding: Finding) -> dict[str, Any]:
    return {
        "code": finding.code.value,
        "severity": finding.level.value,
        "reliability": finding.reliability.value,
        "message": json_text(_file_name_only(finding.message)),
    }


def problem_json(problem: ModuleProblem) -> dict[str, Any]:
    return {
        "lora": problem.lora,
        "name": json_text(problem.name),
        "module": json_text(problem.module),
        "problem": json_text(problem.problem),
    }


def problems_fields(problems: Sequence[ModuleProblem]) -> dict[str, Any]:
    """`problems` (the first `MAX_JSON_PROBLEMS`) and `problems_total` (all of them), for a
    document."""
    return {
        "problems": [problem_json(problem) for problem in problems[:MAX_JSON_PROBLEMS]],
        "problems_total": len(problems),
    }


def compat_document(report: CompatReport) -> dict[str, object]:
    """The report as JSON-ready data."""
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "compat",
        "app_version": anima_merger.__version__,
        "target_blocks": report.target_blocks,
        "light": report.light.value,
        "modules_measured": report.modules_measured,
        "reasons": [_reason(reason) for reason in report.reasons],
        "loras": [_lora(facts) for facts in report.loras],
        "pairs": [_pair(pair, report) for pair in report.pairs],
        "combined": _combined(report.combined),
        "base": _base(report),
        "suggestions": [_suggestion(item) for item in report.suggestions],
        "findings": [finding_json(finding) for finding in report.findings],
        **problems_fields(report.problems),
    }
