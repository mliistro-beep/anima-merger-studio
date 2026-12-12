"""`history.jsonl`: the journal of the History, one JSON line per entry or removal."""

import json
import os
import stat
import threading
import time
from pathlib import Path

import pytest

from anima_merger.core import file_lock
from anima_merger.history import journal
from anima_merger.history.journal import (
    JOURNAL_FILE_NAME,
    HistoryCompactionError,
    HistoryJournalError,
    append_entry,
    journal_file,
    load_journal,
    remove_entry,
)
from tests.unit.history_helpers import entry


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return journal_file(tmp_path / "data")


def test_the_journal_is_in_the_data_folder(tmp_path: Path) -> None:
    assert journal_file(tmp_path) == tmp_path / JOURNAL_FILE_NAME == tmp_path / "history.jsonl"


def test_a_missing_journal_is_an_empty_history(path: Path) -> None:
    loaded = load_journal(path)
    assert loaded.entries == ()
    assert loaded.skipped == 0


def test_entries_are_appended_and_read_back_in_order(path: Path) -> None:
    append_entry(path, entry(1))
    append_entry(path, entry(2))
    loaded = load_journal(path)
    assert loaded.entries == (entry(1), entry(2))
    assert path.read_text(encoding="utf-8").count("\n") == 2


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_the_journal_is_private_to_the_user(path: Path) -> None:
    append_entry(path, entry(1))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_each_line_says_its_version(path: Path) -> None:
    append_entry(path, entry(1))
    remove_entry(path, entry(1).id)
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["v"] for line in lines] == [1, 1]
    assert lines[1] == {"v": 1, "removed": entry(1).id}


def test_a_removed_entry_is_not_listed(path: Path) -> None:
    for number in (1, 2, 3):
        append_entry(path, entry(number))
    remove_entry(path, entry(2).id)
    assert load_journal(path).entries == (entry(1), entry(3))


def test_removing_an_unknown_id_changes_nothing_listed(path: Path) -> None:
    append_entry(path, entry(1))
    remove_entry(path, "f" * 32)
    assert load_journal(path).entries == (entry(1),)


def test_a_removal_needs_a_valid_id(path: Path) -> None:
    with pytest.raises(ValueError, match="id"):
        remove_entry(path, "../x")


def test_a_damaged_line_is_skipped_and_counted(path: Path) -> None:
    append_entry(path, entry(1))
    with path.open("a", encoding="utf-8") as handle:
        handle.write("not json\n")
        handle.write('{"v": 1, "entry": {"id": "bad"}}\n')
        handle.write("[1, 2]\n")
        handle.write('{"v": 1}\n')
    append_entry(path, entry(2))
    loaded = load_journal(path)
    assert loaded.entries == (entry(1), entry(2))
    assert loaded.skipped == 4


def test_a_line_that_is_not_utf8_is_skipped(path: Path) -> None:
    append_entry(path, entry(1))
    with path.open("ab") as handle:
        handle.write(b"\xff\xfe\n")
    assert load_journal(path).skipped == 1


def test_a_line_of_a_newer_version_is_counted_apart(path: Path) -> None:
    append_entry(path, entry(1))
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"v": 3, "entry": {}}\n')
    loaded = load_journal(path)
    assert (loaded.entries, loaded.skipped, loaded.newer) == ((entry(1),), 0, 1)


def test_an_unfinished_last_line_is_skipped(path: Path) -> None:
    append_entry(path, entry(1))
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"v": 1, "entry": {"id"')
    assert load_journal(path).skipped == 1
    append_entry(path, entry(2))  # starts on a line of its own
    assert load_journal(path).entries == (entry(1), entry(2))


def test_the_same_id_twice_keeps_the_first(path: Path) -> None:
    append_entry(path, entry(1))
    append_entry(path, entry(1, command="bake", args=("bake",)))
    assert load_journal(path).entries == (entry(1),)


def test_paths_with_letters_that_are_not_ascii_come_back_the_same(path: Path) -> None:
    odd = Path("/m/caf\u00e9 \u732b.safetensors")
    made = entry(1, outputs=({"path": odd, "size": 1},), args=("merge", str(odd)))
    append_entry(path, made)
    assert load_journal(path).entries == (made,)
    assert path.read_bytes().isascii()


def test_the_newest_entries_are_kept_when_the_journal_grows_too_long(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(journal, "MAX_ENTRIES", 3)
    monkeypatch.setattr(journal, "COMPACT_AT", 5)
    monkeypatch.setattr(journal, "COMPACT_CHECK_BYTES", 0)
    for number in range(1, 6):
        append_entry(path, entry(number))
    assert len(load_journal(path).entries) == 5
    append_entry(path, entry(6))
    loaded = load_journal(path)
    assert loaded.entries == (entry(4), entry(5), entry(6))
    assert path.read_text(encoding="utf-8").count("\n") == 3


def test_compaction_drops_removals_and_damaged_lines(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(journal, "MAX_ENTRIES", 10)
    monkeypatch.setattr(journal, "COMPACT_AT", 3)
    monkeypatch.setattr(journal, "COMPACT_CHECK_BYTES", 0)
    append_entry(path, entry(1))
    remove_entry(path, entry(1).id)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("garbage\n")
    append_entry(path, entry(2))
    assert path.read_text(encoding="utf-8").count("\n") == 1
    assert load_journal(path).entries == (entry(2),)


def test_a_short_journal_is_not_counted_at_every_append(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_path: Path) -> None:
        raise AssertionError("compacted")

    monkeypatch.setattr(journal, "_compact", fail)
    append_entry(path, entry(1))  # far below COMPACT_CHECK_BYTES: no line count, no rewrite


def test_a_journal_that_is_too_big_is_refused(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    append_entry(path, entry(1))
    monkeypatch.setattr(journal, "MAX_JOURNAL_BYTES", 10)
    with pytest.raises(HistoryJournalError, match="too big"):
        load_journal(path)


def test_a_line_that_is_too_long_is_skipped(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    append_entry(path, entry(1))
    monkeypatch.setattr(journal, "MAX_LINE_BYTES", 10)
    assert load_journal(path).skipped == 1


@pytest.mark.skipif(os.name != "posix", reason="links")
def test_a_journal_that_is_a_link_is_never_written_through(path: Path, tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.jsonl"
    target.write_text("", encoding="utf-8")
    path.parent.mkdir(parents=True)
    path.symlink_to(target)
    with pytest.raises(HistoryJournalError, match="link"):
        append_entry(path, entry(1))
    assert target.read_text(encoding="utf-8") == ""


def test_a_journal_that_cannot_be_read_says_what_to_do(path: Path) -> None:
    path.mkdir(parents=True)  # a folder where the file should be
    with pytest.raises(HistoryJournalError, match="could not be read"):
        load_journal(path)


def test_a_journal_that_cannot_be_written_says_what_to_do(path: Path) -> None:
    path.mkdir(parents=True)
    with pytest.raises(HistoryJournalError, match="could not be written"):
        append_entry(path, entry(1))


def test_the_folder_of_the_journal_is_made_when_missing(tmp_path: Path) -> None:
    path = journal_file(tmp_path / "a" / "b")
    append_entry(path, entry(1))
    assert load_journal(path).entries == (entry(1),)


def test_compaction_keeps_the_lines_of_a_newer_version(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(journal, "MAX_ENTRIES", 10)
    monkeypatch.setattr(journal, "COMPACT_AT", 2)
    monkeypatch.setattr(journal, "COMPACT_CHECK_BYTES", 0)
    newer = '{"v":3,"entry":{"future":true}}'
    append_entry(path, entry(1))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(newer + "\n")
    append_entry(path, entry(2))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert newer in lines
    assert len(lines) == 3
    loaded = load_journal(path)
    assert (loaded.entries, loaded.newer) == ((entry(1), entry(2)), 1)


def test_a_journal_too_big_in_bytes_is_compacted_to_a_smaller_size(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    append_entry(path, entry(1))
    line = path.stat().st_size
    monkeypatch.setattr(journal, "COMPACT_CHECK_BYTES", 0)
    monkeypatch.setattr(journal, "COMPACT_BYTES", line * 4)
    monkeypatch.setattr(journal, "COMPACT_TARGET_BYTES", line * 2)
    for number in range(2, 6):
        append_entry(path, entry(number))
    assert load_journal(path).entries == (entry(4), entry(5))


def test_a_failed_compaction_keeps_the_entry_and_says_so(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(journal, "COMPACT_AT", 0)
    monkeypatch.setattr(journal, "COMPACT_CHECK_BYTES", 0)
    monkeypatch.setattr(journal, "MAX_JOURNAL_BYTES", 10)  # the rewrite cannot read it back
    with pytest.raises(HistoryCompactionError, match="could not be shortened"):
        append_entry(path, entry(1))
    assert entry(1).id in path.read_text(encoding="utf-8")


@pytest.mark.skipif(os.name != "posix", reason="file modes")
def test_an_existing_journal_others_may_read_is_made_private(path: Path) -> None:
    path.parent.mkdir(parents=True)
    path.write_text("", encoding="utf-8")
    path.chmod(0o644)
    append_entry(path, entry(1))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.skipif(os.name != "posix", reason="file locks")
def test_an_append_waits_while_another_run_holds_the_journal(path: Path) -> None:
    done = threading.Event()

    def append() -> None:
        append_entry(path, entry(2))
        done.set()

    append_entry(path, entry(1))
    with file_lock.locked(path):
        worker = threading.Thread(target=append)
        worker.start()
        time.sleep(0.2)
        assert not done.is_set()
    worker.join(timeout=10)
    assert load_journal(path).entries == (entry(1), entry(2))


def test_a_rewritten_journal_never_holds_more_lines_than_the_entries_kept(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(journal, "MAX_ENTRIES", 3)
    monkeypatch.setattr(journal, "COMPACT_AT", 4)
    monkeypatch.setattr(journal, "COMPACT_CHECK_BYTES", 0)
    path.parent.mkdir(parents=True)
    path.write_text("".join(f'{{"v":3,"entry":{{"n":{n}}}}}\n' for n in range(2)), encoding="utf-8")
    for number in range(1, 4):
        append_entry(path, entry(number))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert load_journal(path).entries == (entry(3),)


@pytest.mark.skipif(os.name != "posix", reason="file modes")
def test_a_journal_that_cannot_be_made_private_says_what_to_do(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(_descriptor: int, _mode: int) -> None:
        raise PermissionError("not the owner")

    path.parent.mkdir(parents=True)
    path.write_text("", encoding="utf-8")
    path.chmod(0o644)
    monkeypatch.setattr(os, "fchmod", refused)
    with pytest.raises(HistoryJournalError, match="could not be written"):
        append_entry(path, entry(1))


def test_an_operation_that_ran_is_written_as_version_1_without_its_origin(path: Path) -> None:
    append_entry(path, entry(1))
    line = json.loads(path.read_text(encoding="utf-8"))
    assert line["v"] == 1
    assert "origin" not in line["entry"]


def test_a_file_added_is_written_as_version_2_and_read_back(path: Path) -> None:
    added = entry(2, origin="added")
    append_entry(path, entry(1))
    append_entry(path, added)

    line = json.loads(path.read_text(encoding="utf-8").splitlines()[1])
    assert (line["v"], line["entry"]["origin"]) == (2, "added")
    assert load_journal(path).entries == (entry(1), added)


def test_a_version_1_line_cannot_say_it_was_added(path: Path) -> None:
    line = {"v": 1, "entry": entry(1, origin="added").model_dump(mode="json")}
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    assert load_journal(path).skipped == 1


def test_compaction_keeps_the_origin_of_a_file_added(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(journal, "COMPACT_AT", 2)
    monkeypatch.setattr(journal, "COMPACT_CHECK_BYTES", 0)
    for number in (1, 2, 3):
        append_entry(path, entry(number, origin="added" if number == 2 else "run"))
    versions = [json.loads(line)["v"] for line in path.read_text(encoding="utf-8").splitlines()]
    assert versions == [1, 2, 1]
    assert load_journal(path).entries[1].origin == "added"
