"""reattach and reanchor: the user's data follow a file that moved, found by SHA-256."""

import os
import shutil
from pathlib import Path

from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.io_tensor import FileChanged
from anima_merger.library.model import Anchor, FileRecord, LibraryIndex, RunRecord, UserData
from anima_merger.library.moves import reanchor, reattach
from anima_merger.library.runs import runs_of
from anima_merger.library.scan import scan_library
from tests.unit.library_helpers import make_epoch


class Hasher:
    def __init__(self) -> None:
        self.paths: list[Path] = []

    def __call__(self, path: Path) -> str:
        self.paths.append(path)
        return sha256_of_file(path)


def anchor_of(path: Path) -> Anchor:
    stat = path.stat()
    return Anchor(
        name=path.name, size=stat.st_size, sha256=sha256_of_file(path), mtime_ns=stat.st_mtime_ns
    )


def scanned(lib: Path) -> LibraryIndex:
    return scan_library(LibraryIndex(), [lib]).index


def test_a_moved_training_takes_its_data_along(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    final = make_epoch(lib / "old", "acl", 2, final=True)
    make_epoch(lib / "old", "acl", 1)
    make_epoch(lib / "other", "zzz", 1, seed=99)
    record = RunRecord(
        folder=lib / "old",
        name="acl",
        data=UserData(type="character"),
        chosen="acl.safetensors",
        anchor=anchor_of(final),
    )
    size = final.stat().st_size
    shutil.move(lib / "old", lib / "new")
    hasher = Hasher()

    index, moved = reattach(scanned(lib).model_copy(update={"runs": (record,)}), hasher)

    assert moved == 1
    (run,) = [run for run in runs_of(index) if run.name == "acl"]
    assert run.folder == lib / "new" and run.data.type == "character"
    assert run.chosen is not None and run.chosen.name == "acl.safetensors"
    # only the files of the same size as the anchor were hashed, and their hash is kept
    assert all(path.stat().st_size == size for path in hasher.paths)
    assert any(f.sha256 is not None for f in index.files)


def test_a_renamed_anchor_file_renames_the_choice(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    final = make_epoch(lib / "old", "acl", 2, final=True)
    record = RunRecord(
        folder=lib / "old", name="acl", chosen="acl.safetensors", anchor=anchor_of(final)
    )
    (lib / "new").mkdir()
    final.rename(lib / "new" / "acl-renamed.safetensors")

    index, moved = reattach(scanned(lib).model_copy(update={"runs": (record,)}), Hasher())

    assert moved == 1
    assert index.runs[0].chosen == index.runs[0].anchor.name == "acl-renamed.safetensors"


def test_a_choice_that_is_not_the_anchor_is_kept_when_present(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    final = make_epoch(lib / "old", "acl", 2, final=True)
    make_epoch(lib / "old", "acl", 1)
    record = RunRecord(
        folder=lib / "old", name="acl", chosen="acl-000001.safetensors", anchor=anchor_of(final)
    )
    shutil.move(lib / "old", lib / "new")
    index, _ = reattach(scanned(lib).model_copy(update={"runs": (record,)}), Hasher())
    assert index.runs[0].chosen == "acl-000001.safetensors"

    # a chosen epoch that is not there is kept: it is chosen again if its file comes back
    gone = record.model_copy(update={"chosen": "acl-000009.safetensors"})
    index, _ = reattach(scanned(lib).model_copy(update={"runs": (gone,)}), Hasher())
    assert index.runs[0].chosen == "acl-000009.safetensors"


def test_a_training_that_already_has_data_is_not_given_others(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    final = make_epoch(lib / "new", "acl", 2, final=True)
    old = RunRecord(
        folder=lib / "gone", name="acl", data=UserData(note="old"), anchor=anchor_of(final)
    )
    present = RunRecord(
        folder=lib / "new", name="acl", data=UserData(note="new"), anchor=anchor_of(final)
    )

    index, moved = reattach(scanned(lib).model_copy(update={"runs": (old, present)}), Hasher())

    assert moved == 0 and index.runs == (old, present)


def test_a_moved_file_takes_its_own_data_along(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    epoch = make_epoch(lib / "a", "acl", 1)
    record = FileRecord(path=epoch, data=UserData(note="best"), anchor=anchor_of(epoch))
    (lib / "b").mkdir()
    moved_to = lib / "b" / epoch.name
    epoch.rename(moved_to)

    index, moved = reattach(scanned(lib).model_copy(update={"file_data": (record,)}), Hasher())

    assert moved == 1 and index.file_data[0].path == moved_to


def test_nothing_pending_hashes_nothing(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    make_epoch(lib, "acl", 1)
    hasher = Hasher()
    index = scanned(lib)
    assert reattach(index, hasher) == (index, 0) and hasher.paths == []


def test_a_file_that_cannot_be_hashed_is_skipped(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    final = make_epoch(lib / "old", "acl", 2, final=True)
    record = RunRecord(folder=lib / "gone", name="acl", anchor=anchor_of(final))

    def failing(path: Path) -> str:
        raise FileChanged(path)

    index, moved = reattach(scanned(lib).model_copy(update={"runs": (record,)}), failing)
    assert moved == 0 and index.runs == (record,)


def test_a_cancelled_reattach_stops_hashing(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    final = make_epoch(lib / "old", "acl", 2, final=True)
    record = RunRecord(folder=lib / "gone", name="acl", anchor=anchor_of(final))
    hasher = Hasher()
    index, moved = reattach(
        scanned(lib).model_copy(update={"runs": (record,)}), hasher, cancel=lambda: True
    )
    assert moved == 0 and hasher.paths == []


def test_a_run_whose_anchor_file_was_deleted_is_anchored_again(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    first = make_epoch(lib / "acl", "acl", 1)
    last = make_epoch(lib / "acl", "acl", 2, final=True)
    record = RunRecord(folder=lib / "acl", name="acl", anchor=anchor_of(first))
    first.unlink()

    index = reanchor(scanned(lib).model_copy(update={"runs": (record,)}), Hasher())

    assert index.runs[0].anchor == anchor_of(last)


def test_a_run_whose_anchor_file_changed_is_anchored_again_and_others_are_left(
    tmp_path: Path,
) -> None:
    lib = tmp_path / "lib"
    last = make_epoch(lib / "acl", "acl", 2, final=True)
    stale = Anchor(name=last.name, size=1, sha256="0" * 64)
    fine = make_epoch(lib / "b", "b", 1)
    records = (
        RunRecord(folder=lib / "acl", name="acl", anchor=stale),
        RunRecord(folder=lib / "b", name="b", anchor=anchor_of(fine)),
        RunRecord(folder=lib / "gone", name="x", anchor=stale),
    )
    hasher = Hasher()

    index = reanchor(scanned(lib).model_copy(update={"runs": records}), hasher)

    assert index.runs[0].anchor == anchor_of(last)
    assert index.runs[1:] == records[1:] and hasher.paths == [last]


def test_reanchor_skips_a_file_that_cannot_be_hashed(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    last = make_epoch(lib / "acl", "acl", 2, final=True)
    record = RunRecord(
        folder=lib / "acl", name="acl", anchor=Anchor(name=last.name, size=1, sha256="0" * 64)
    )

    def failing(path: Path) -> str:
        raise OSError(f"{path} unreadable")

    index = reanchor(scanned(lib).model_copy(update={"runs": (record,)}), failing)
    assert index.runs == (record,)


def test_a_known_hash_is_not_computed_again(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    final = make_epoch(lib / "new", "acl", 2, final=True)
    record = RunRecord(folder=lib / "gone", name="acl", anchor=anchor_of(final))
    index = scanned(lib)
    known = index.model_copy(
        update={
            "files": tuple(
                f.model_copy(update={"sha256": record.anchor.sha256}) for f in index.files
            ),
            "runs": (record,),
        }
    )
    hasher = Hasher()
    assert reattach(known, hasher)[1] == 1 and hasher.paths == []


def test_a_cancel_between_two_candidates_stops_the_search(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    first = make_epoch(lib / "new", "acl", 1)
    make_epoch(lib / "new", "acl", 2)
    record = RunRecord(
        folder=lib / "gone",
        name="acl",
        anchor=Anchor(name="x.safetensors", size=first.stat().st_size, sha256="0" * 64),
    )
    asked = iter([False, True])
    hasher = Hasher()
    index, moved = reattach(
        scanned(lib).model_copy(update={"runs": (record,)}), hasher, cancel=lambda: next(asked)
    )
    assert moved == 0 and len(hasher.paths) == 1


def test_two_records_of_the_same_file_give_it_to_the_first_only(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    epoch = make_epoch(lib / "a", "acl", 1)
    anchor = anchor_of(epoch)
    records = (
        FileRecord(path=lib / "x" / epoch.name, data=UserData(note="first"), anchor=anchor),
        FileRecord(path=lib / "y" / epoch.name, data=UserData(note="second"), anchor=anchor),
    )
    index, moved = reattach(scanned(lib).model_copy(update={"file_data": records}), Hasher())
    assert moved == 1
    assert [r.path for r in index.file_data] == [epoch, lib / "y" / epoch.name]


def test_an_anchor_file_rewritten_with_the_same_size_is_anchored_again(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    last = make_epoch(lib / "acl", "acl", 2, final=True)
    record = RunRecord(folder=lib / "acl", name="acl", anchor=anchor_of(last))
    make_epoch(lib / "acl", "acl", 2, final=True, seed=77)  # a training run again: same size
    os.utime(last, ns=(1, record.anchor.mtime_ns + 1))  # type: ignore[operator]
    assert last.stat().st_size == record.anchor.size

    index = reanchor(scanned(lib).model_copy(update={"runs": (record,)}), Hasher())

    assert index.runs[0].anchor == anchor_of(last) != record.anchor


def test_an_anchor_without_a_date_is_trusted_while_the_size_is_the_same(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    last = make_epoch(lib / "acl", "acl", 2, final=True)
    old = anchor_of(last).model_copy(update={"mtime_ns": None})  # an index written before
    record = RunRecord(folder=lib / "acl", name="acl", anchor=old)
    hasher = Hasher()
    index = reanchor(scanned(lib).model_copy(update={"runs": (record,)}), hasher)
    assert index.runs == (record,) and hasher.paths == []


def test_the_record_of_a_file_rewritten_in_place_is_anchored_again(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    epoch = make_epoch(lib / "a", "acl", 1)
    record = FileRecord(path=epoch, data=UserData(note="best"), anchor=anchor_of(epoch))
    make_epoch(lib / "a", "acl", 1, seed=55)
    os.utime(epoch, ns=(1, record.anchor.mtime_ns + 1))  # type: ignore[operator]
    gone = FileRecord(path=lib / "x.safetensors", data=UserData(note="x"), anchor=record.anchor)

    index = reanchor(scanned(lib).model_copy(update={"file_data": (record, gone)}), Hasher())

    assert index.file_data == (record.model_copy(update={"anchor": anchor_of(epoch)}), gone)


def test_the_search_for_moved_files_reports_its_progress(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    first = make_epoch(lib / "new", "acl", 1)
    make_epoch(lib / "new", "acl", 2)
    record = RunRecord(
        folder=lib / "gone",
        name="acl",
        anchor=Anchor(name="x.safetensors", size=first.stat().st_size, sha256="0" * 64),
    )
    steps: list[tuple[int, int]] = []
    reattach(
        scanned(lib).model_copy(update={"runs": (record,)}),
        Hasher(),
        progress=lambda done, total: steps.append((done, total)),
    )
    assert steps == [(1, 2), (2, 2)]


def _chosen_first(lib: Path, final: Path) -> RunRecord:
    return RunRecord(
        folder=final.parent, name="acl", chosen="acl-000001.safetensors", anchor=anchor_of(final)
    )


def test_the_choice_follows_a_training_moved_and_renamed(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    make_epoch(lib / "old", "acl", 1)
    record = _chosen_first(lib, make_epoch(lib / "old", "acl", 2, final=True))
    shutil.move(lib / "old", lib / "new")
    for path in sorted((lib / "new").iterdir()):
        path.rename(path.with_name(path.name.replace("acl", "hero")))

    index, moved = reattach(scanned(lib).model_copy(update={"runs": (record,)}), sha256_of_file)

    assert moved == 1 and index.runs[0].chosen == "hero-000001.safetensors"


def test_a_choice_without_its_renamed_file_is_left_as_it_was(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    final = make_epoch(lib / "acl", "acl", 2, final=True)
    record = _chosen_first(lib, final)
    final.rename(final.with_name("hero.safetensors"))

    index = reanchor(scanned(lib).model_copy(update={"runs": (record,)}), sha256_of_file)

    assert index.runs[0].chosen == "acl-000001.safetensors"
    assert index.runs[0].anchor.name == "hero.safetensors"


def test_a_stop_while_a_renamed_training_is_looked_for_leaves_its_record(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    make_epoch(lib / "acl", "acl", 1)
    final = make_epoch(lib / "acl", "acl", 2, final=True)
    record = _chosen_first(lib, final)
    for path in sorted((lib / "acl").iterdir()):
        path.rename(path.with_name(path.name.replace("acl", "hero")))
    index = scanned(lib)
    files = tuple(  # the hash of the last file is known, as after another edit
        f.model_copy(update={"sha256": "b" * 64}) if f.name == "hero.safetensors" else f
        for f in index.files
    )
    before = index.model_copy(update={"runs": (record,), "files": files})

    assert reanchor(before, sha256_of_file, cancel=lambda: True).runs == (record,)


def _covered(lib: Path, cover: Path) -> RunRecord:
    final = lib / "old" / "acl.safetensors"
    return RunRecord(folder=lib / "old", name="acl", cover=cover, anchor=anchor_of(final))


def test_a_cover_inside_a_moved_training_follows_it(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    make_epoch(lib / "old", "acl", 2, final=True)
    record = _covered(lib, lib / "old" / "sample" / "a.png")
    shutil.move(lib / "old", lib / "new")

    index, moved = reattach(scanned(lib).model_copy(update={"runs": (record,)}), sha256_of_file)

    assert moved == 1 and index.runs[0].cover == lib / "new" / "sample" / "a.png"


def test_a_cover_outside_a_moved_training_stays_where_it_is(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    make_epoch(lib / "old", "acl", 2, final=True)
    elsewhere = tmp_path / "Pictures" / "a.png"
    record = _covered(lib, elsewhere)
    shutil.move(lib / "old", lib / "new")

    index, _ = reattach(scanned(lib).model_copy(update={"runs": (record,)}), sha256_of_file)

    assert index.runs[0].cover == elsewhere
