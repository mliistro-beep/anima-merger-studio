"""scan_library: headers read once, unchanged files reused, user data never touched."""

import os
import shutil
from pathlib import Path

from anima_merger.core.hashing import sha256_of_file
from anima_merger.library.facts import read_file_facts
from anima_merger.library.model import (
    Anchor,
    CivitaiFacts,
    FileFacts,
    LibraryIndex,
    RunRecord,
    UserData,
)
from anima_merger.library.runs import runs_of
from anima_merger.library.scan import rebase_scan, scan_library
from tests.unit.library_helpers import make_epoch


class Counting:
    def __init__(self) -> None:
        self.read: list[Path] = []
        self.hashed: list[Path] = []

    def facts(self, path: Path) -> FileFacts:
        self.read.append(path)
        return read_file_facts(path)

    def sha(self, path: Path) -> str:
        self.hashed.append(path)
        return sha256_of_file(path)


def library(tmp_path: Path) -> Path:
    lib = tmp_path / "lib"
    make_epoch(lib / "acl", "acl", 1)
    make_epoch(lib / "acl", "acl", 2, final=True)
    make_epoch(lib / "style", "sty", 1, final=True)
    return lib


def scan(index: LibraryIndex, lib: Path, counting: Counting, **more: object):  # type: ignore[no-untyped-def]
    return scan_library(
        index,
        [lib],
        read_facts=counting.facts,
        hash_file=counting.sha,
        **more,  # type: ignore[arg-type]
    )


def test_a_first_scan_reads_every_header(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    steps: list[tuple[int, int]] = []

    outcome = scan(LibraryIndex(), lib, counting, progress=lambda d, t: steps.append((d, t)))

    assert outcome.read == 3 and outcome.reused == 0 and not outcome.cancelled
    assert [run.name for run in runs_of(outcome.index)] == ["acl", "sty"]
    assert steps == [(1, 3), (2, 3), (3, 3)] and counting.hashed == []
    assert outcome.missing_folders == () and outcome.unreadable_folders == ()


def test_a_second_scan_reuses_unchanged_files_and_reads_changed_ones(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    first = scan(LibraryIndex(), lib, counting).index
    changed = lib / "style" / "sty.safetensors"
    os.utime(changed, ns=(1, 1))
    counting.read.clear()

    outcome = scan(first, lib, counting)

    assert counting.read == [changed]
    assert outcome.read == 1 and outcome.reused == 2


def test_a_file_read_by_an_older_reader_is_read_again(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    first = scan(LibraryIndex(), lib, counting).index
    old = first.model_copy(
        update={"files": tuple(f.model_copy(update={"reader": 0}) for f in first.files)}
    )

    assert scan(old, lib, counting).read == 3


def test_the_known_hash_of_an_unchanged_file_is_kept(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    first = scan(LibraryIndex(), lib, counting).index
    hashed = first.model_copy(
        update={"files": tuple(f.model_copy(update={"sha256": "e" * 64}) for f in first.files)}
    )
    assert {f.sha256 for f in scan(hashed, lib, counting).index.files} == {"e" * 64}


def test_files_that_left_the_folders_leave_the_index_but_user_data_stay(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    first = scan(LibraryIndex(), lib, counting).index
    record = RunRecord(
        folder=lib / "style",
        name="sty",
        data=UserData(note="keep me"),
        anchor=Anchor(name="sty.safetensors", size=1, sha256="0" * 64),
    )
    shutil.rmtree(lib / "style")

    outcome = scan(first.model_copy(update={"runs": (record,)}), lib, counting)

    assert [run.name for run in runs_of(outcome.index)] == ["acl"]
    assert outcome.index.runs == (record,)


def test_a_cancelled_scan_keeps_what_it_read_and_the_old_facts_of_the_rest(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    first = scan(LibraryIndex(), lib, counting).index
    for path in (lib / "acl").iterdir():
        os.utime(path, ns=(1, 1))
    counting.read.clear()
    asked = iter([False, True])

    outcome = scan(first, lib, counting, cancel=lambda: next(asked, True))

    assert outcome.cancelled and outcome.read == 1
    assert len(outcome.index.files) == 3  # the unread ones keep their old facts


def test_a_file_that_vanishes_during_the_scan_is_left_out(tmp_path: Path) -> None:
    lib = library(tmp_path)
    victim = lib / "style" / "sty.safetensors"

    def vanishing(path: Path) -> FileFacts:
        if path == victim:
            victim.unlink()
        return read_file_facts(path)

    outcome = scan_library(LibraryIndex(), [lib], read_facts=vanishing)
    assert {f.path.name for f in outcome.index.files} == {
        "acl-000001.safetensors",
        "acl.safetensors",
    }


def test_missing_folders_are_reported(tmp_path: Path) -> None:
    outcome = scan_library(LibraryIndex(), [tmp_path / "gone"])
    assert outcome.missing_folders == (tmp_path / "gone",) and outcome.index.files == ()


def test_unreadable_files_are_counted(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "bad.safetensors").write_bytes(b"junk")
    outcome = scan_library(LibraryIndex(), [lib])
    assert outcome.unreadable_files == 1 and outcome.index.files[0].problem is not None


def test_cancel_before_the_first_file_changes_nothing(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    outcome = scan(LibraryIndex(), lib, counting, cancel=lambda: True)
    assert outcome.cancelled and outcome.read == 0 and outcome.index.files == ()


def test_a_known_file_removed_during_the_scan_is_left_out(tmp_path: Path) -> None:
    lib = library(tmp_path)
    first = scan_library(LibraryIndex(), [lib]).index
    victim = lib / "style" / "sty.safetensors"

    def remove_victim(done: int, total: int) -> None:
        del total
        if done == 1:
            victim.unlink()

    outcome = scan_library(first, [lib], progress=remove_victim)
    assert victim not in {f.path for f in outcome.index.files} and outcome.reused == 2


def test_the_default_hash_finds_a_moved_training(tmp_path: Path) -> None:
    lib = library(tmp_path)
    final = lib / "style" / "sty.safetensors"
    record = RunRecord(
        folder=lib / "old-style",
        name="sty",
        anchor=Anchor(name=final.name, size=final.stat().st_size, sha256=sha256_of_file(final)),
    )
    outcome = scan_library(LibraryIndex(runs=(record,)), [lib])
    assert outcome.reattached == 1 and outcome.index.runs[0].folder == lib / "style"


def test_a_scan_without_changes_meanwhile_is_kept_as_it_is(tmp_path: Path) -> None:
    lib = library(tmp_path)
    start = LibraryIndex()
    scanned = scan_library(start, [lib]).index
    assert rebase_scan(start, scanned, start) is scanned


def test_data_written_during_a_scan_are_kept(tmp_path: Path) -> None:
    lib = library(tmp_path)
    start = LibraryIndex()
    scanned = scan_library(start, [lib]).index
    final = lib / "style" / "sty.safetensors"
    written = RunRecord(
        folder=lib / "style",
        name="sty",
        data=UserData(note="written meanwhile"),
        anchor=Anchor(name=final.name, size=final.stat().st_size, sha256=sha256_of_file(final)),
    )
    current = LibraryIndex(runs=(written,))

    rebased = rebase_scan(start, scanned, current)

    assert rebased.files == scanned.files and rebased.runs == (written,)


def test_a_file_whose_name_cannot_be_kept_is_skipped_and_named(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    odd = lib / "acl" / "bad\nname.safetensors"
    shutil.copy(lib / "acl" / "acl.safetensors", odd)

    outcome = scan(LibraryIndex(), lib, counting)

    assert outcome.skipped == (odd,) and outcome.read == 3
    assert odd not in {item.path for item in outcome.index.files}


def test_a_cancel_while_looking_for_moved_files_marks_the_scan_cancelled(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    first = scan(LibraryIndex(), lib, counting).index
    acl = lib / "acl" / "acl.safetensors"
    record = RunRecord(
        folder=lib / "gone",
        name="acl",
        anchor=Anchor(name="x.safetensors", size=acl.stat().st_size, sha256="0" * 64),
    )
    steps: list[tuple[int, int]] = []

    outcome = scan(
        first.model_copy(update={"runs": (record,)}),
        lib,
        counting,
        cancel=lambda: len(counting.hashed) >= 1,
        hash_progress=lambda done, total: steps.append((done, total)),
    )

    assert outcome.cancelled and len(counting.hashed) == 1 and steps[0][0] == 1
    assert outcome.index.runs == (record,)


def test_a_rebase_can_be_cancelled_and_reports_its_progress(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    start = scan(LibraryIndex(), lib, counting).index
    acl = lib / "acl" / "acl.safetensors"
    record = RunRecord(
        folder=lib / "gone",
        name="acl",
        anchor=Anchor(name="x.safetensors", size=acl.stat().st_size, sha256="0" * 64),
    )
    current = start.model_copy(update={"runs": (record,)})
    steps: list[tuple[int, int]] = []

    merged = rebase_scan(
        start,
        start,
        current,
        hash_file=counting.sha,
        cancel=lambda: len(counting.hashed) >= 1,
        progress=lambda done, total: steps.append((done, total)),
    )

    assert merged.runs == (record,) and len(counting.hashed) == 1 and steps[0][0] == 1


def test_a_complete_scan_remembers_when_and_which_folders(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    gone = tmp_path / "gone"

    outcome = scan_library(
        LibraryIndex(), [lib, gone], read_facts=counting.facts, now_ns=lambda: 42
    )

    assert outcome.index.scanned_folders == (lib, gone) and outcome.index.scanned_at_ns == 42


def test_a_cancelled_scan_keeps_the_last_complete_one(tmp_path: Path) -> None:
    lib = library(tmp_path)
    old = LibraryIndex(scanned_folders=(tmp_path / "old",), scanned_at_ns=7)

    outcome = scan_library(old, [lib], cancel=lambda: True, now_ns=lambda: 42)

    assert outcome.index.scanned_folders == (tmp_path / "old",)
    assert outcome.index.scanned_at_ns == 7


def test_a_rebase_keeps_what_the_scan_remembers(tmp_path: Path) -> None:
    lib, counting = library(tmp_path), Counting()
    start = LibraryIndex()
    scanned = scan_library(start, [lib], now_ns=lambda: 42).index
    current = start.model_copy(update={"file_data": ()} | {"runs": ()})
    changed = current.model_copy(
        update={
            "runs": (
                RunRecord(
                    folder=tmp_path / "x",
                    name="x",
                    anchor=Anchor(name="x.safetensors", size=1, sha256="0" * 64),
                ),
            )
        }
    )

    merged = rebase_scan(start, scanned, changed, hash_file=counting.sha)

    assert merged.scanned_folders == (lib,) and merged.scanned_at_ns == 42


def test_a_rebase_keeps_the_answers_and_hashes_written_meanwhile(tmp_path: Path) -> None:
    lib = library(tmp_path)
    start = scan_library(LibraryIndex(), [lib]).index
    scanned = scan_library(start, [lib], now_ns=lambda: 42).index
    sha = "a" * 64
    answer = CivitaiFacts(sha256=sha, site="com", checked_at_ns=1, found=False)
    files = tuple(item.model_copy(update={"sha256": sha}) for item in start.files)
    current = start.model_copy(update={"civitai": (answer,), "files": files})

    merged = rebase_scan(start, scanned, current)

    assert merged.civitai == (answer,) and merged.scanned_at_ns == 42
    assert [item.sha256 for item in merged.files] == [sha] * len(files)


def test_a_rebase_keeps_the_answers_of_info_files_read_by_the_scan(tmp_path: Path) -> None:
    lib = library(tmp_path)
    start = scan_library(LibraryIndex(), [lib]).index
    from_file = CivitaiFacts(
        sha256="b" * 64, site="com", checked_at_ns=2, found=False, source="file"
    )
    gone = CivitaiFacts(sha256="c" * 64, site="com", checked_at_ns=3, found=False, source="file")
    start = start.model_copy(update={"civitai": (gone,)})
    scanned = start.model_copy(update={"civitai": (from_file,)})  # read one, dropped one
    searched = CivitaiFacts(sha256="a" * 64, site="com", checked_at_ns=1, found=False)
    current = start.model_copy(update={"civitai": (gone, searched)})

    merged = rebase_scan(start, scanned, current)

    assert set(merged.civitai) == {searched, from_file}


def test_a_search_made_meanwhile_wins_over_an_info_file_read_by_the_scan(tmp_path: Path) -> None:
    lib = library(tmp_path)
    start = scan_library(LibraryIndex(), [lib]).index
    sha = "b" * 64
    from_file = CivitaiFacts(sha256=sha, site="com", checked_at_ns=2, found=False, source="file")
    scanned = start.model_copy(update={"civitai": (from_file,)})
    searched = CivitaiFacts(sha256=sha, site="com", checked_at_ns=1, found=False)
    current = start.model_copy(update={"civitai": (searched,)})

    merged = rebase_scan(start, scanned, current)

    assert merged.civitai == (searched,)
