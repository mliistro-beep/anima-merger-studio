"""The lines the trash question gets about files that served to make files of this app."""

from pathlib import Path

import pytest

from anima_merger.history.dependents import SourceUse
from anima_merger.history.journal import append_entry, journal_file
from anima_merger.library.named_files import KnownFile
from anima_merger.viewmodel.library_trash_sources import (
    MAX_NAMES,
    SourcesRead,
    read_uses,
    uses_lines,
)
from tests.unit.history_helpers import entry

A = Path("/m/a.safetensors")


def use(name: str = "a", made: tuple[str, ...] = ("out",), **fields: object) -> SourceUse:
    values: dict[str, object] = {
        "path": Path(f"/m/{name}.safetensors"),
        "made": tuple(Path(f"/m/{item}.safetensors") for item in made),
        "gone": 0,
        "reliability": "certo",
    }
    values.update(fields)
    return SourceUse(**values)  # type: ignore[arg-type]


def test_no_use_and_no_problem_add_nothing() -> None:
    assert uses_lines(SourcesRead((), "")) == ()


def test_a_use_names_the_file_what_it_made_and_how_sure() -> None:
    lines = uses_lines(SourcesRead((use(made=("out", "baked")),), ""))

    text = "\n".join(lines)
    assert "files of this app" in lines[0]
    assert "- a.safetensors: used to make out.safetensors, baked.safetensors (certo)" in text
    assert "Load into the page" in lines[-1] and "trash" in lines[-1]


def test_a_use_matched_by_path_says_so() -> None:
    text = "\n".join(uses_lines(SourcesRead((use(reliability="probabile"),), "")))

    assert "probabile" in text and "path" in text


def test_operations_whose_files_are_gone_are_counted() -> None:
    text = "\n".join(uses_lines(SourcesRead((use(made=(), gone=2),), "")))

    assert "2 operations whose files are no longer there" in text


def test_many_names_are_cut_with_a_count() -> None:
    made = tuple(f"m{number}" for number in range(MAX_NAMES + 3))
    files = tuple(use(f"f{number}") for number in range(MAX_NAMES + 2))

    text = "\n".join(uses_lines(SourcesRead((use(made=made), *files[1:]), "")))

    assert "m4.safetensors" in text and "m5.safetensors" not in text
    assert "and 3 more" in text
    assert "f5.safetensors" not in text
    assert "and 2 more files" in text


def test_a_history_that_cannot_be_read_is_said() -> None:
    (line,) = uses_lines(SourcesRead((), "the disk is gone"))

    assert "the disk is gone" in line and "not known" in line


def test_the_journal_is_read_for_the_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(tmp_path / "data"))
    journal = journal_file(tmp_path / "data")
    journal.parent.mkdir(parents=True)
    out = tmp_path / "out.safetensors"
    out.write_bytes(b"x")
    append_entry(journal, entry(1, outputs=({"path": out, "size": 1},)))

    got = read_uses(tmp_path / "settings.json", (KnownFile(A, "a" * 64),))

    assert got.problem == ""
    assert [(item.path, item.made) for item in got.uses] == [(A, (out,))]


def test_no_history_yet_is_no_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(tmp_path / "data"))

    assert read_uses(tmp_path / "settings.json", (KnownFile(A, None),)) == SourcesRead((), "")


def test_a_journal_that_cannot_be_read_gives_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(tmp_path / "data"))
    journal_file(tmp_path / "data").mkdir(parents=True)  # a folder where the file should be

    got = read_uses(tmp_path / "settings.json", (KnownFile(A, None),))

    assert got.uses == () and got.problem
