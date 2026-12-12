"""The History page's data: the journal read for the window, the table, the filters and the
detail of an entry (with what is still on disk)."""

import json
from pathlib import Path

import pytest

from anima_merger.history.journal import append_entry, journal_file, load_journal
from anima_merger.history.location import journal_path_for
from anima_merger.history.model import HistoryEntry
from anima_merger.history.search import HistoryQuery
from anima_merger.runtime.settings import Settings, save_settings
from anima_merger.viewmodel.history_detail import detail_lines, detail_of
from anima_merger.viewmodel.history_state import (
    HistoryState,
    note_lines,
    read_history,
    remove_entries,
)
from anima_merger.viewmodel.history_table import (
    COLUMNS,
    ORIGIN_CHOICES,
    OUTCOME_CHOICES,
    column_titles,
    command_choices,
    empty_text,
    filtered,
    table_rows,
)
from tests.unit.history_helpers import entry


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "data"
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(folder))
    return folder


def state_of(*entries: object, path: Path = Path("/d/history.jsonl")) -> HistoryState:
    return HistoryState(entries=tuple(entries), skipped=0, newer=0, path=path)  # type: ignore[arg-type]


# -- where the journal is and reading it --------------------------------------------------------


def test_the_journal_of_the_settings_data_folder_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR", raising=False)
    chosen = tmp_path / "chosen"
    settings = Settings(data_dir=chosen)
    assert journal_path_for(settings, "linux", {}, tmp_path) == chosen / "history.jsonl"


def test_the_variable_wins_over_the_settings(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "chosen")
    environ = {"ANIMA_MERGER_DATA_DIR": str(tmp_path / "env")}
    assert journal_path_for(settings, "linux", environ, tmp_path) == journal_file(tmp_path / "env")


def test_reading_gives_the_newest_entry_first(tmp_path: Path, data_dir: Path) -> None:
    for number in (1, 2, 3):
        append_entry(journal_file(data_dir), entry(number))
    state = read_history(tmp_path / "settings.json")
    assert state.entries == (entry(3), entry(2), entry(1))
    assert state.path == journal_file(data_dir)


def test_reading_a_missing_history_creates_nothing(tmp_path: Path, data_dir: Path) -> None:
    state = read_history(tmp_path / "settings.json")
    assert state.entries == ()
    assert not data_dir.exists()


def test_the_data_folder_saved_in_the_settings_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR", raising=False)
    settings_path = tmp_path / "settings.json"
    save_settings(settings_path, Settings(data_dir=tmp_path / "chosen"))
    append_entry(journal_file(tmp_path / "chosen"), entry(1))
    assert read_history(settings_path).entries == (entry(1),)


def test_lines_that_were_not_used_are_told(tmp_path: Path, data_dir: Path) -> None:
    path = journal_file(data_dir)
    append_entry(path, entry(1))
    with path.open("a", encoding="utf-8") as handle:
        handle.write("garbage\n" + json.dumps({"v": 9, "entry": {}}) + "\n")
    state = read_history(tmp_path / "settings.json")
    lines = note_lines(state)
    assert (state.skipped, state.newer) == (1, 1)
    assert any("1 line of the History file could not be read" in line for line in lines)
    assert any("newer version" in line for line in lines)
    assert note_lines(state_of(entry(1))) == ()


def test_removing_entries_leaves_the_others_and_touches_no_file(
    tmp_path: Path, data_dir: Path
) -> None:
    path = journal_file(data_dir)
    out = tmp_path / "out.safetensors"
    out.write_bytes(b"x")
    for number in (1, 2, 3):
        append_entry(path, entry(number, outputs=({"path": out, "size": 1},)))
    remove_entries(path, (entry(1).id, entry(3).id))
    assert load_journal(path).entries == (entry(2, outputs=({"path": out, "size": 1},)),)
    assert out.read_bytes() == b"x"


# -- the table and its filters -------------------------------------------------------------------


def test_a_row_has_the_time_outcome_command_duration_and_first_file() -> None:
    (row,) = table_rows((entry(1),))
    assert row.entry_id == entry(1).id
    assert len(row.cells) == len(COLUMNS) == len(column_titles())
    started, outcome, command, took, written = row.cells
    assert started == entry(1).started.astimezone().strftime("%Y-%m-%d %H:%M")
    assert (outcome, command, took, written) == ("Finished", "merge", "12.5 s", "out.safetensors")


def test_a_failed_row_shows_its_error_and_many_files_say_how_many_more() -> None:
    failed = entry(1, outcome="failed", exit_code=1, error="boom", outputs=())
    many = entry(
        2,
        outputs=({"path": Path("/m/x.png")}, {"path": Path("/m/y.png")}),
        outputs_dropped=3,
    )
    rows = table_rows((failed, many))
    assert rows[0].cells[1:] == ("Failed", "merge", "12.5 s", "boom")
    assert rows[1].cells[4] == "x.png (+4 more)"


def test_a_row_without_files_or_error_shows_a_dash() -> None:
    (row,) = table_rows((entry(1, outputs=()),))
    assert row.cells[4] == "-"


def test_control_characters_of_the_journal_are_shown_escaped() -> None:
    (row,) = table_rows((entry(1, outcome="failed", exit_code=1, error="a\x1b[2Jb", outputs=()),))
    assert "\x1b" not in row.cells[4]


def test_the_filters_search_outcome_and_command() -> None:
    a = entry(1)
    b = entry(2, outcome="failed", exit_code=1, error="disk full", outputs=())
    c = entry(3, command="bake", args=("bake", "/m/x.safetensors"))
    entries = (c, b, a)
    assert filtered(entries, HistoryQuery()) == entries
    assert filtered(entries, HistoryQuery(outcome="failed")) == (b,)
    assert filtered(entries, HistoryQuery(command="bake")) == (c,)
    assert filtered(entries, HistoryQuery(text="DISK")) == (b,)


def test_the_outcome_choices_start_with_any() -> None:
    assert OUTCOME_CHOICES[0] == ("Any outcome", None)
    assert [value for _label, value in OUTCOME_CHOICES[1:]] == ["finished", "failed", "cancelled"]


def test_the_command_choices_are_the_commands_in_the_history_sorted() -> None:
    entries = (entry(1, command="grid", args=("grid",)), entry(2), entry(3))
    assert command_choices(entries) == (("Any command", None), ("grid", "grid"), ("merge", "merge"))


def test_the_empty_texts_say_why_nothing_is_listed() -> None:
    assert "recorded when they end" in empty_text(total=0, shown=0)
    assert "No entry matches" in empty_text(total=3, shown=0)
    assert empty_text(total=3, shown=2) == ""


# -- the detail ---------------------------------------------------------------------------------


def test_the_detail_says_which_files_are_still_there(tmp_path: Path) -> None:
    kept, gone = tmp_path / "kept.safetensors", tmp_path / "gone.safetensors"
    kept.write_bytes(b"12345")
    source = tmp_path / "a.safetensors"
    made = entry(
        1,
        cwd=tmp_path,
        outputs=({"path": kept, "size": 5}, {"path": gone, "size": 9}),
        sources=({"path": source, "sha256": None},),
    )
    detail = detail_of(made)
    assert [(f.path, f.present) for f in detail.outputs] == [(kept, True), (gone, False)]
    assert [(f.path, f.present) for f in detail.sources] == [(source, False)]
    text = "\n".join(detail_lines(detail))
    assert str(kept) in text and "not there any more" in text
    assert "SHA-256 not known" in text
    assert "Finished (exit code 0)" in text
    assert str(tmp_path) in text


def test_the_folder_to_open_is_the_one_of_the_first_file_still_there(tmp_path: Path) -> None:
    folder = tmp_path / "out"
    folder.mkdir()
    made = entry(
        1,
        cwd=tmp_path,
        outputs=({"path": tmp_path / "gone" / "x.png"}, {"path": folder / "y.png"}),
    )
    assert detail_of(made).folder == folder


def test_without_files_the_folder_to_open_is_the_working_folder_or_none(tmp_path: Path) -> None:
    assert detail_of(entry(1, cwd=tmp_path, outputs=())).folder == tmp_path
    assert detail_of(entry(1, cwd=tmp_path / "gone", outputs=())).folder is None


def test_the_picture_is_the_first_png_written_that_is_still_there(tmp_path: Path) -> None:
    png = tmp_path / "b.png"
    png.write_bytes(b"\x89PNG")
    made = entry(
        1,
        cwd=tmp_path,
        outputs=(
            {"path": tmp_path / "x.safetensors"},
            {"path": tmp_path / "a.png"},
            {"path": png},
        ),
    )
    assert detail_of(made).picture == png
    assert detail_of(entry(1)).picture is None


def test_the_command_can_be_copied_only_when_it_is_safe() -> None:
    assert detail_of(entry(1)).copyable == (
        "anima-merger merge /m/a.safetensors /m/b.safetensors --out /m/out.safetensors"
    )
    unsafe = entry(1, args=("merge", "/m/a‮.safetensors"))
    detail = detail_of(unsafe)
    assert detail.copyable is None
    assert "‮" not in detail.command


def test_the_detail_lists_the_files_not_listed_and_an_error(tmp_path: Path) -> None:
    made = entry(
        1,
        cwd=tmp_path,
        outcome="cancelled",
        exit_code=130,
        error="stopped",
        outputs=(),
        outputs_dropped=2,
        sources=(),
    )
    text = "\n".join(detail_lines(detail_of(made)))
    assert "Cancelled (exit code 130)" in text
    assert "Error: stopped" in text
    assert "2 more files were written" in text
    assert "Models read: none named in the command line" in text


def test_the_detail_says_what_can_be_loaded_or_resumed(tmp_path: Path) -> None:
    model = tmp_path / "out.safetensors"
    model.write_bytes(b"x")
    merged = detail_of(entry(1, outputs=({"path": model},)))
    assert (merged.load, merged.resume) == (model, None)

    grid = detail_of(entry(2, command="grid", args=("grid", "--model", "/m/a.safetensors")))
    assert grid.load is None
    assert isinstance(grid.resume, str)  # its folder is not known


# -- entries added from a file (M4.9c2) ------------------------------------------------------


def added_entry() -> HistoryEntry:
    return entry(3, origin="added", args=("merge",), duration_s=0.0)


def test_an_added_entry_says_added_in_the_time_column() -> None:
    (row,) = table_rows((added_entry(),))

    assert row.cells[3] == "added"


def test_the_origin_choices_start_with_any() -> None:
    assert [value for _label, value in ORIGIN_CHOICES] == [None, "run", "added"]


def test_the_detail_of_an_added_entry_says_no_command_ran() -> None:
    detail = detail_of(added_entry())

    text = "\n".join(detail_lines(detail))

    assert "Added to the History from the file" in text
    assert "no command ran" in text
    assert "took" not in text
    assert detail.copyable is None  # there is no command line to run again
