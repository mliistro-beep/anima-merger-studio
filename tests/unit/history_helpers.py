"""Entries of the History for the tests."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from anima_merger.history.model import HistoryEntry

START = datetime(2026, 12, 4, 10, 0, 0, tzinfo=UTC)


def entry(number: int = 1, **fields: Any) -> HistoryEntry:
    """A finished merge, `number` minutes after START, with an id made from `number` (its first
    eight characters differ from those of any other number)."""
    values: dict[str, Any] = {
        "id": f"{number:04x}" * 8,
        "command": "merge",
        "args": ("merge", "/m/a.safetensors", "/m/b.safetensors", "--out", "/m/out.safetensors"),
        "cwd": Path("/m"),
        "started": START + timedelta(minutes=number),
        "duration_s": 12.5,
        "outcome": "finished",
        "exit_code": 0,
        "error": None,
        "outputs": ({"path": Path("/m/out.safetensors"), "size": 1234},),
        "sources": (
            {"path": Path("/m/a.safetensors"), "sha256": "a" * 64},
            {"path": Path("/m/b.safetensors"), "sha256": None},
        ),
        "app_version": "0.1.0",
    }
    values.update(fields)
    return HistoryEntry.model_validate(values)
