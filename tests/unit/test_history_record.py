"""Building the History entry of a run from what the run noted, and the hashes of its sources."""

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from anima_merger.core.arch import detect_anima
from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.io import read_header
from anima_merger.core.merge_ckpt import merge_checkpoints
from anima_merger.core.merge_request import MergeRequest
from anima_merger.core.weights_options import build_weights
from anima_merger.history.model import MAX_ARG_CHARS, MAX_ERROR_CHARS
from anima_merger.history.record import (
    RunFacts,
    build_entry,
    hashes_by_name,
    recipe_hashes,
    source_candidates,
)
from tests.unit.merge_helpers import ckpt

STARTED = datetime(2026, 12, 4, 9, 30, tzinfo=UTC)
ID = "c" * 32


def facts(tmp_path: Path, **fields: object) -> RunFacts:
    values: dict[str, object] = {
        "command": "merge",
        "args": ("merge", "a.safetensors", "b.safetensors", "--out", "out.safetensors"),
        "cwd": tmp_path,
        "started": STARTED,
        "duration_s": 3.25,
        "exit_code": 0,
        "written": (),
        "written_dropped": 0,
        "errors": (),
        "candidates": (),
        "app_version": "0.1.0",
    }
    values.update(fields)
    return RunFacts(**values)  # type: ignore[arg-type]


def test_a_finished_run_becomes_an_entry_with_its_files_and_sizes(tmp_path: Path) -> None:
    out = tmp_path / "out.safetensors"
    out.write_bytes(b"12345")
    made = build_entry(facts(tmp_path, written=(out,)), entry_id=ID, hashes={})
    assert (made.id, made.command, made.outcome, made.exit_code) == (ID, "merge", "finished", 0)
    assert made.args[0] == "merge" and made.cwd == tmp_path
    assert (made.started, made.duration_s) == (STARTED, 3.25)
    assert [(f.path, f.size) for f in made.outputs] == [(out, 5)]
    assert made.error is None


def test_a_file_that_is_gone_has_no_size(tmp_path: Path) -> None:
    gone = tmp_path / "gone.png"
    made = build_entry(facts(tmp_path, written=(gone,)), entry_id=ID, hashes={})
    assert made.outputs[0].size is None


def test_a_failed_run_keeps_its_last_error(tmp_path: Path) -> None:
    made = build_entry(
        facts(tmp_path, exit_code=1, errors=("first", "the file is missing")),
        entry_id=ID,
        hashes={},
    )
    assert (made.outcome, made.error) == ("failed", "the file is missing")


def test_a_cancelled_run_is_said_so(tmp_path: Path) -> None:
    made = build_entry(facts(tmp_path, exit_code=130), entry_id=ID, hashes={})
    assert made.outcome == "cancelled"


def test_a_long_error_is_cut(tmp_path: Path) -> None:
    long = "x" * (MAX_ERROR_CHARS + 50)
    made = build_entry(facts(tmp_path, exit_code=1, errors=(long,)), entry_id=ID, hashes={})
    assert made.error is not None and len(made.error) == MAX_ERROR_CHARS
    assert made.error.endswith("...")


def test_texts_with_bytes_that_are_not_utf8_are_kept_escaped(tmp_path: Path) -> None:
    odd = os.fsdecode(b"caf\xe9.safetensors")
    made = build_entry(
        facts(tmp_path, args=("merge", odd), exit_code=1, errors=(f"bad {odd}",)),
        entry_id=ID,
        hashes={},
    )
    assert made.args[1] == "caf\\xe9.safetensors"
    assert made.error == "bad caf\\xe9.safetensors"


def test_a_written_path_that_cannot_be_kept_is_counted_as_dropped(tmp_path: Path) -> None:
    odd = tmp_path / os.fsdecode(b"caf\xe9.png")
    fine = tmp_path / "fine.png"
    made = build_entry(
        facts(tmp_path, written=(odd, fine), written_dropped=2), entry_id=ID, hashes={}
    )
    assert [f.path for f in made.outputs] == [fine]
    assert made.outputs_dropped == 3


def test_a_long_argument_is_cut(tmp_path: Path) -> None:
    made = build_entry(
        facts(tmp_path, args=("merge", "y" * (MAX_ARG_CHARS + 1))), entry_id=ID, hashes={}
    )
    assert len(made.args[1]) == MAX_ARG_CHARS


def test_a_clock_that_went_back_gives_a_zero_duration(tmp_path: Path) -> None:
    made = build_entry(facts(tmp_path, duration_s=-2.0), entry_id=ID, hashes={})
    assert made.duration_s == 0.0


def test_sources_get_the_hash_of_their_name_from_the_recipes(tmp_path: Path) -> None:
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    made = build_entry(
        facts(tmp_path, candidates=(a, b)), entry_id=ID, hashes={"a.safetensors": "d" * 64}
    )
    assert [(s.path, s.sha256) for s in made.sources] == [(a, "d" * 64), (b, None)]


def test_an_output_is_not_its_own_source(tmp_path: Path) -> None:
    out = tmp_path / "out.safetensors"
    out.write_bytes(b"x")
    made = build_entry(facts(tmp_path, written=(out,), candidates=(out,)), entry_id=ID, hashes={})
    assert made.sources == ()


def test_the_candidates_are_the_safetensors_files_named_by_the_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.safetensors").write_bytes(b"x")
    (tmp_path / "B.SAFETENSORS").write_bytes(b"x")
    (tmp_path / "labels.csv").write_text("x", encoding="utf-8")
    (tmp_path / "dir.safetensors").mkdir()
    values = [
        "a.safetensors",
        [Path("B.SAFETENSORS"), "missing.safetensors"],
        "labels.csv",
        "dir.safetensors",
        3,
        None,
        ("a.safetensors",),
    ]
    assert source_candidates(values, tmp_path) == (
        tmp_path / "a.safetensors",
        tmp_path / "B.SAFETENSORS",
    )


def test_the_hashes_are_read_from_the_recipe_of_a_merged_model(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", seed=1)
    b = ckpt(tmp_path, "b.safetensors", seed=2)
    headers = (read_header(a), read_header(b))
    weights = build_weights(detect_anima(headers[0]).profile, weights="global=0.5")
    request = MergeRequest(method="weighted_sum", inputs=headers, weights=weights)
    out = tmp_path / "out.safetensors"
    merge_checkpoints(request, out, protected=[])
    hashes = recipe_hashes((out, tmp_path / "not-a-model.png", tmp_path / "gone.safetensors"))
    assert hashes == {"a.safetensors": sha256_of_file(a), "b.safetensors": sha256_of_file(b)}


def test_a_file_without_a_recipe_gives_no_hash(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", seed=1)
    assert recipe_hashes((a,)) == {}


def test_a_file_that_is_not_safetensors_inside_gives_no_hash(tmp_path: Path) -> None:
    fake = tmp_path / "fake.safetensors"
    fake.write_bytes(b"not a model")
    assert recipe_hashes((fake,)) == {}


def test_two_sources_with_the_same_name_get_no_hash(tmp_path: Path) -> None:
    a, b = tmp_path / "x" / "model.safetensors", tmp_path / "y" / "model.safetensors"
    made = build_entry(
        facts(tmp_path, candidates=(a, b)), entry_id=ID, hashes={"model.safetensors": "d" * 64}
    )
    assert [(s.path, s.sha256) for s in made.sources] == [(a, None), (b, None)]


def test_a_name_with_two_different_hashes_in_the_recipes_gives_none() -> None:
    recipes = [
        {"sources": [{"file_name": "m.safetensors", "sha256": "a" * 64}]},
        {"sources": [{"file_name": "m.safetensors", "sha256": "b" * 64}]},
        {"inputs": [{"file_name": "n.safetensors", "sha256": "c" * 64}] * 2},
    ]
    assert hashes_by_name(recipes) == {"n.safetensors": "c" * 64}
