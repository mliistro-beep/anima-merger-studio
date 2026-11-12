"""The JSON document of a LoRA analysis (the checkpoint one is `analysis_document`).

Plain JSON types only (dict, list, str, int, float, bool, None) with its own `schema_version`
(1) and `kind` "lora". Like the checkpoint document it holds no time stamp and no folder name, and
the same inputs give the same bytes (`app_version` aside). A number that is not defined (not
measured yet, or not finite) is `null`, so the file can be written with `allow_nan=False`. Text
that came from the file was already escaped and shortened by the analysis; the file name is
escaped here (`escape_surrogates`) like in the checkpoint document.

Every field of the analysis is there: the tags are the 20 most frequent per folder the analysis
keeps, every setting is listed with its state (`ok`, `shortened` or `not_readable`).
"""

import json
import math
import re
from collections.abc import Iterable
from dataclasses import asdict
from typing import Any

import anima_merger
from anima_merger.core.analyze_types import DtypeCount, MetaItem, NameList
from anima_merger.core.escape import escape_surrogates
from anima_merger.core.lora_analysis_types import (
    CellRow,
    GenerationChoice,
    LoraAnalysis,
    ModuleRow,
    WeightMeasures,
)
from anima_merger.core.lora_setting import Setting
from anima_merger.core.lora_tags import TagFolder, TagsInfo, TriggerCandidate
from anima_merger.core.lora_training_dataset import DatasetInfo
from anima_merger.core.lora_training_info import TrainingInfo, TrainingTimes
from anima_merger.core.safety_turbo import TurboSign
from anima_merger.core.safety_types import Finding

LORA_SCHEMA_VERSION = 1
_PATH_PREFIX = re.compile(r"""^(?:'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"): """)


def _number(value: float | None) -> float | None:
    """A float as it goes to JSON: None for a number that is not defined or not finite."""
    return value if value is not None and math.isfinite(value) else None


def _names(items: NameList) -> dict[str, Any]:
    return {"total": items.total, "shown": list(items.shown)}


def _setting(setting: Setting) -> dict[str, Any]:
    state = "not_readable" if setting.value is None else "shortened" if setting.shortened else "ok"
    return {"key": setting.key, "value": setting.value, "state": state}


def _settings(settings: Iterable[Setting]) -> list[dict[str, Any]]:
    return [_setting(setting) for setting in settings]


def _optional_setting(setting: Setting | None) -> dict[str, Any] | None:
    return None if setting is None else _setting(setting)


def _times(times: TrainingTimes) -> dict[str, Any]:
    return {
        "started": _optional_setting(times.started),
        "finished": _optional_setting(times.finished),
        "duration_seconds": _number(times.duration_seconds),
    }


def _dataset(dataset: DatasetInfo) -> dict[str, Any]:
    return {
        "folders": [
            {"folder": f.folder, "repeats": f.repeats, "images": f.images} for f in dataset.folders
        ],
        "folders_total": dataset.folders_total,
        "folders_readable": dataset.folders_readable,
        "settings": _settings(dataset.settings),
        "resolution": dataset.resolution,
    }


def _training(training: TrainingInfo) -> dict[str, Any]:
    return {
        "training": _settings(training.training),
        "dataset": _dataset(training.dataset),
        "noise": _settings(training.noise),
        "base_model": _settings(training.base_model),
        "times": _times(training.times),
        "tool": _settings(training.tool),
        "other_keys": _names(training.other_keys),
        "reliability": training.reliability.value,
    }


def _tag_folder(folder: TagFolder) -> dict[str, Any]:
    return {
        "folder": folder.folder,
        "images": folder.images,
        "images_estimated": folder.images_estimated,
        "tag_total": folder.tag_total,
        "tags": [{"tag": t.tag, "count": t.count} for t in folder.tags],
    }


def _candidate(candidate: TriggerCandidate) -> dict[str, Any]:
    data = asdict(candidate)
    data["fraction"] = _number(candidate.fraction)
    return data


def _tags(tags: TagsInfo) -> dict[str, Any]:
    return {
        "state": tags.state,
        "folders": [_tag_folder(f) for f in tags.folders],
        "folders_total": tags.folders_total,
        "candidates": [_candidate(c) for c in tags.candidates],
        "candidates_total": tags.candidates_total,
        "skipped_entries": tags.skipped_entries,
        "reliability": tags.reliability.value,
    }


def _module(row: ModuleRow) -> dict[str, Any]:
    return {
        "module": row.module,
        "group": row.group,
        "block": row.block,
        "component": row.component,
        "rank": row.rank,
        "alpha": _number(row.alpha),
        "alpha_source": row.alpha_source,
        "scale": _number(row.scale),
        "norm": _number(row.norm),
        "energy": _number(row.energy),
        "effective_rank_90": row.effective_rank_90,
        "effective_rank_95": row.effective_rank_95,
        "problem": row.problem,
    }


def _cell(cell: CellRow) -> dict[str, Any]:
    return {
        "block": cell.block,
        "component": cell.component,
        "target_group": cell.target_group,
        "modules": cell.modules,
        "energy": _number(cell.energy),
        "norm": _number(cell.norm),
        "share": _number(cell.share),
    }


def _weights(weights: WeightMeasures | None) -> dict[str, Any] | None:
    if weights is None:
        return None
    return {
        "block_count": weights.block_count,
        "dit_modules": weights.dit_modules,
        "dit_energy": _number(weights.dit_energy),
        "dit_norm": _number(weights.dit_norm),
        "text_encoder": {
            "modules": weights.text_encoder.modules,
            "energy": _number(weights.text_encoder.energy),
            "norm": _number(weights.text_encoder.norm),
        },
        "max_module_norm": _number(weights.max_module_norm),
        "near_zero_threshold": _number(weights.near_zero_threshold),
        "zero_modules": weights.zero_modules,
        "negligible": _names(weights.negligible),
        "unreadable": _names(weights.unreadable),
        "cells": [_cell(c) for c in weights.cells],
    }


def _generation(choice: GenerationChoice | None) -> dict[str, Any] | None:
    if choice is None:
        return None
    return {
        "blocks": choice.blocks,
        "label": choice.label,
        "how": choice.how,
        "flagged": choice.flagged,
        "notes": list(choice.notes),
        "reliability": choice.reliability.value,
    }


def _turbo(sign: TurboSign | None) -> dict[str, Any] | None:
    if sign is None:
        return None
    return {
        "source": sign.source,
        "key": sign.key,
        "in_key": sign.in_key,
        "sources": list(sign.sources),
        "unreadable": sign.unreadable,
    }


def _without_path(text: str) -> str:
    """`text` without the quoted path the core puts before a message (`'/a/b.safetensors': ...`):
    the document names files by file name only."""
    return _PATH_PREFIX.sub("", text, count=1)


def _finding(finding: Finding) -> dict[str, Any]:
    return {
        "code": finding.code.value,
        "severity": finding.level.value,
        "reliability": finding.reliability.value,
        "message": _without_path(finding.message),
    }


def _dtype(item: DtypeCount) -> dict[str, Any]:
    return {"dtype": item.dtype, "tensors": item.tensors, "parameters": item.parameters}


def _meta(total: int, items: tuple[MetaItem, ...]) -> dict[str, Any]:
    return {"total": total, "items": [{"key": i.key, "value": i.value} for i in items]}


def _metadata(analysis: LoraAnalysis) -> dict[str, Any]:
    metadata = analysis.metadata
    return {
        "recipe": None if metadata.recipe is None else json.loads(metadata.recipe.to_json()),
        "recipe_problem": metadata.recipe_problem,
        "training": _meta(metadata.training_total, metadata.training),
        "others": _meta(metadata.others_total, metadata.others),
    }


def _network(analysis: LoraAnalysis) -> dict[str, Any] | None:
    if analysis.network is None:
        return None
    data = asdict(analysis.network)
    return {key: _number(v) if isinstance(v, float) else v for key, v in data.items()}


def _ranks(analysis: LoraAnalysis) -> dict[str, Any] | None:
    ranks = analysis.ranks
    if ranks is None:
        return None
    return {
        "minimum": ranks.minimum,
        "median": _number(ranks.median),
        "maximum": ranks.maximum,
        "counts": [{"rank": c.rank, "modules": c.modules} for c in ranks.counts],
    }


def lora_analysis_document(analysis: LoraAnalysis) -> dict[str, object]:
    """The analysis as JSON-ready data."""
    return {
        "schema_version": LORA_SCHEMA_VERSION,
        "kind": "lora",
        "app_version": anima_merger.__version__,
        "file": {
            "name": escape_surrogates(analysis.file_name),
            "size_bytes": analysis.size_bytes,
            "tensor_count": analysis.tensor_count,
            "parameter_count": analysis.parameter_count,
            "format": analysis.file_format,
            "variants": list(analysis.variants),
            "anima_modules": analysis.anima_modules,
        },
        "dtypes": [_dtype(d) for d in analysis.dtypes],
        "generation": _generation(analysis.generation),
        "network": _network(analysis),
        "turbo": _turbo(analysis.turbo),
        "ranks": _ranks(analysis),
        "groups": [
            {"group": g.group, "modules": g.modules, "rank_min": g.rank_min, "rank_max": g.rank_max}
            for g in analysis.groups
        ],
        "modules": [_module(row) for row in analysis.modules],
        "weights": _weights(analysis.weights),
        "weights_note": analysis.weights_note,
        "findings": [_finding(f) for f in analysis.findings],
        "metadata": _metadata(analysis),
        "training": _training(analysis.training),
        "tags": _tags(analysis.tags),
    }
