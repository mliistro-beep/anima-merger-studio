"""One entry of the History, validated when it is made and when it is read back."""

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from anima_merger.history.model import (
    MAX_ARGS,
    MAX_ERROR_CHARS,
    HistoryEntry,
    new_entry_id,
    outcome_of,
)
from tests.unit.history_helpers import entry


def test_a_good_entry_keeps_its_values() -> None:
    made = entry(3)
    assert made.command == "merge"
    assert made.outputs[0].path == Path("/m/out.safetensors")
    assert made.sources[1].sha256 is None
    assert made.started.tzinfo is not None


def test_an_entry_cannot_be_changed() -> None:
    made = entry()
    with pytest.raises(ValidationError):
        made.command = "bake"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", "not-hex"),
        ("id", "a" * 31),
        ("command", ""),
        ("command", "merge\n"),
        ("args", ()),
        ("args", ("merge", "a\x00b")),
        ("args", ("merge",) * (MAX_ARGS + 1)),
        ("cwd", Path("relative")),
        ("started", datetime(2026, 12, 4)),  # no time zone
        ("duration_s", -1.0),
        ("duration_s", float("nan")),
        ("outcome", "done"),
        ("error", "x" * (MAX_ERROR_CHARS + 1)),
        ("outputs", ({"path": Path("rel.png"), "size": 1},)),
        ("outputs", ({"path": Path("/a.png"), "size": -1},)),
        ("sources", ({"path": Path("/a.safetensors"), "sha256": "XYZ"},)),
        ("app_version", ""),
    ],
)
def test_a_wrong_value_is_refused(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        entry(**{field: value})


def test_an_unknown_field_is_refused() -> None:
    data = entry().model_dump(mode="json")
    data["extra"] = 1
    with pytest.raises(ValidationError):
        HistoryEntry.model_validate(data)


def test_an_entry_read_back_from_json_is_the_same() -> None:
    made = entry(7, error="the file is missing", outcome="failed", exit_code=1)
    again = HistoryEntry.model_validate(made.model_dump(mode="json"))
    assert again == made


def test_the_first_argument_is_the_command() -> None:
    with pytest.raises(ValidationError, match="command"):
        entry(args=("bake", "x"))


def test_new_ids_are_different_hex_texts() -> None:
    ids = {new_entry_id() for _ in range(50)}
    assert len(ids) == 50
    assert all(len(i) == 32 and int(i, 16) >= 0 for i in ids)


@pytest.mark.parametrize(
    ("code", "outcome"),
    [(0, "finished"), (130, "cancelled"), (1, "failed"), (141, "failed"), (3, "failed")],
)
def test_the_outcome_follows_the_exit_code(code: int, outcome: str) -> None:
    assert outcome_of(code) == outcome


def test_an_entry_ran_unless_it_says_it_was_added() -> None:
    assert entry(1).origin == "run"
    assert entry(1, origin="added").origin == "added"
    with pytest.raises(ValidationError):
        entry(1, origin="imported")
