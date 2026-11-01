"""The info file of a run: what is needed to reproduce the tables.

A JSON document (UTF-8, sorted keys, two-space indent) with the date and time (UTC), the versions
of the app, Python, torch, numpy and pydantic, the SHA-256 of the labels file, the inputs (files
or folders, as absolute paths; a name that is not valid UTF-8 has `\\xNN` escapes), whether the
folders were searched recursively, the counts (maps, skipped files by reason, null maps, units
per group, what the scan left out: skipped links, ignored pickle files and unreadable folders,
and, when a labels file was given, how many LoRA got a label, how many did not and how many rows
of the labels file matched no LoRA; null without labels) and whether the SHA-256 of every LoRA
was computed (the per-file table has the `sha256` column only then).
"""

import json
import os
import platform
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import numpy
import pydantic
import torch

import anima_merger
from anima_merger.core.blockmap.groups import GroupsReport
from anima_merger.core.blockmap.labels import LoraLabels, label_usage
from anima_merger.core.blockmap.result import BlockMapResult
from anima_merger.core.escape import escape_surrogates
from anima_merger.core.safe_write import write_text_file

INFO_SUFFIX = ".json"
_INDENT = 2


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": numpy.__version__,
        "pydantic": pydantic.VERSION,
    }


def info_document(
    result: BlockMapResult,
    report: GroupsReport,
    labels: LoraLabels | None,
    *,
    inputs: Iterable[str | os.PathLike[str]],
    recursive: bool,
    hashed: bool,
    now: datetime | None = None,
) -> dict[str, object]:
    """The facts of a run as plain data (JSON-ready); `now` defaults to the current time."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    by_reason = Counter(item.reason.value for item in result.skipped)
    usage = None if labels is None else label_usage(labels, [m.path for m in result.maps])
    return {
        "app_version": anima_merger.__version__,
        "counts": {
            "ignored": len(result.ignored),
            "labeled_files": None if usage is None else usage.labeled_files,
            "mapped": len(result.maps),
            "null_maps": len(report.null_maps),
            "skipped": len(result.skipped),
            "skipped_by_reason": dict(sorted(by_reason.items())),
            "skipped_links": len(result.skipped_links),
            "unreadable_folders": len(result.unreadable_folders),
            "unused_label_rows": None if usage is None else len(usage.unused_rows),
            "unlabeled_files": None if usage is None else usage.unlabeled_files,
            "units": report.units,
            "units_per_group": {f"{g.kind}:{g.name}": g.n for g in report.groups},
        },
        "created_utc": moment.isoformat(timespec="seconds"),
        "hash_files": hashed,
        "inputs": [escape_surrogates(str(Path(os.path.abspath(p)))) for p in inputs],
        "labels": None
        if labels is None
        else {"path": escape_surrogates(str(labels.source)), "sha256": labels.sha256},
        "recursive": recursive,
        "versions": _versions(),
    }


def write_info(
    document: dict[str, object],
    dest: str | os.PathLike[str],
    *,
    suffix: str = INFO_SUFFIX,
    overwrite: bool = False,
    protected: Iterable[Path] = (),
) -> Path:
    """Write the info document as JSON text; `suffix` may be changed (for example `.txt`)."""
    text = json.dumps(document, indent=_INDENT, sort_keys=True, ensure_ascii=False) + "\n"
    return write_text_file(text, dest, suffix=suffix, overwrite=overwrite, protected=protected)
