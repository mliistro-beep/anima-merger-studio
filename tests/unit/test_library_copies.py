"""Identical copies of a LoRA in more than one folder: hashed by size, listed once."""

from pathlib import Path

from anima_merger.library.copies import Copies, find_copies, hash_same_size, listed_runs
from anima_merger.library.model import LibraryIndex
from anima_merger.library.runs import Run, runs_of
from tests.unit.library_index_helpers import facts, run_record

A = "a" * 64
B = "b" * 64
C = "c" * 64
MINE = Path("/home/u/LoRA")
KRITA = Path("/home/u/krita/loras")


def test_only_files_alike_in_another_folder_are_hashed() -> None:
    index = LibraryIndex(
        files=(
            facts("/l/a.safetensors", "a", size=10),
            facts("/k/a.safetensors", "a", size=10),
            facts("/l/b.safetensors", "b", size=20),
            facts("/l/e/e-000001.safetensors", "e", size=30, epoch=1),
            facts("/l/e/e-000002.safetensors", "e", size=30, epoch=2),
            facts("/l/f/f.safetensors", "f", size=30, epoch=2),
            facts("/l/g/x.safetensors", "g", size=40),
            facts("/l/g/y.safetensors", "g", size=40),
        )
    )
    asked: list[Path] = []

    def hash_file(path: Path) -> str:
        asked.append(path)
        return A

    hashed = hash_same_size(index, hash_file)

    assert asked == [Path("/l/a.safetensors"), Path("/k/a.safetensors")]
    assert [item.sha256 for item in hashed.files] == [A, A, *[None] * 6]


def test_known_hashes_are_not_made_again() -> None:
    index = LibraryIndex(
        files=(
            facts("/l/a.safetensors", "a", size=10, sha256=A),
            facts("/k/a.safetensors", "a", size=10),
        )
    )
    asked: list[Path] = []

    def hash_file(path: Path) -> str:
        asked.append(path)
        return A

    hash_same_size(index, hash_file)

    assert asked == [Path("/k/a.safetensors")]


def test_nothing_to_hash_returns_the_same_index() -> None:
    index = LibraryIndex(files=(facts("/l/a.safetensors", size=10),))

    assert hash_same_size(index, lambda path: A) is index


def test_an_unreadable_file_keeps_no_hash() -> None:
    index = LibraryIndex(
        files=(facts("/l/a.safetensors", size=10), facts("/k/a.safetensors", size=10))
    )

    def hash_file(path: Path) -> str:
        if path.parent == Path("/k"):
            raise OSError("gone")
        return A

    hashed = hash_same_size(index, hash_file)

    assert [item.sha256 for item in hashed.files] == [A, None]


def test_no_hash_at_all_returns_the_same_index() -> None:
    index = LibraryIndex(
        files=(facts("/l/a.safetensors", size=10), facts("/k/a.safetensors", size=10))
    )

    def refuse(path: Path) -> str:
        raise OSError("gone")

    assert hash_same_size(index, refuse) is index


def test_a_cancel_keeps_the_hashes_made_so_far() -> None:
    index = LibraryIndex(
        files=(facts("/l/a.safetensors", size=10), facts("/k/a.safetensors", size=10))
    )
    steps: list[tuple[int, int]] = []
    asked: list[Path] = []

    def hash_file(path: Path) -> str:
        asked.append(path)
        return A

    hashed = hash_same_size(
        index,
        hash_file,
        cancel=lambda: len(asked) == 1,
        progress=lambda done, total: steps.append((done, total)),
    )

    assert [item.sha256 for item in hashed.files] == [A, None]
    assert steps == [(1, 2)]


def soba_index() -> LibraryIndex:
    return LibraryIndex(
        files=(
            facts(f"{KRITA}/sfbrb/soba-000008.safetensors", "soba", epoch=8, sha256=A),
            facts(f"{KRITA}/sfbrb/soba.safetensors", "soba", epoch=10, sha256=B),
            facts(f"{MINE}/soba/soba-000007.safetensors", "soba", epoch=7, sha256=C),
            facts(f"{MINE}/soba/soba-000008.safetensors", "soba", epoch=8, sha256=A),
            facts(f"{MINE}/soba/soba.safetensors", "soba", epoch=10, sha256=B),
        )
    )


def test_a_training_made_only_of_copies_is_listed_once() -> None:
    runs = runs_of(soba_index())

    copies = find_copies(runs, (MINE, KRITA))

    assert copies.hidden == {(KRITA / "sfbrb", "soba")}
    assert [run.folder for run in listed_runs(runs, copies)] == [MINE / "soba"]


def test_each_copy_names_the_others() -> None:
    copies = find_copies(runs_of(soba_index()), (MINE, KRITA))

    assert copies.others(MINE / "soba" / "soba.safetensors") == (
        KRITA / "sfbrb" / "soba.safetensors",
    )
    assert copies.others(KRITA / "sfbrb" / "soba.safetensors") == (
        MINE / "soba" / "soba.safetensors",
    )
    assert copies.others(MINE / "soba" / "soba-000007.safetensors") == ()


def test_the_first_folder_of_the_library_keeps_the_training() -> None:
    runs = runs_of(soba_index())

    copies = find_copies(runs, (KRITA, MINE))

    # The training in KRITA has no file of its own; the one in MINE has epoch 7: both stay.
    assert copies.hidden == frozenset()


def test_a_full_copy_in_a_later_folder_goes_whichever_the_order() -> None:
    index = LibraryIndex(
        files=(
            facts(f"{MINE}/x/x.safetensors", "x", sha256=A),
            facts(f"{KRITA}/x/x.safetensors", "x", sha256=A),
        )
    )
    runs = runs_of(index)

    assert find_copies(runs, (KRITA, MINE)).hidden == {(MINE / "x", "x")}
    assert find_copies(runs, (MINE, KRITA)).hidden == {(KRITA / "x", "x")}


def test_outside_the_folders_the_path_decides() -> None:
    index = LibraryIndex(
        files=(
            facts("/b/x/x.safetensors", "x", sha256=A),
            facts("/a/x/x.safetensors", "x", sha256=A),
        )
    )

    assert find_copies(runs_of(index), ()).hidden == {(Path("/b/x"), "x")}


def test_two_copies_in_the_same_folder_stay_listed() -> None:
    index = LibraryIndex(
        files=(
            facts("/l/x/x.safetensors", "x", sha256=A),
            facts("/l/x/y.safetensors", "y", sha256=A),
        )
    )

    copies = find_copies(runs_of(index), (Path("/l"),))

    assert copies.hidden == frozenset()
    assert copies.others(Path("/l/x/x.safetensors")) == ()  # not in another folder


def test_same_hash_and_another_size_is_no_copy() -> None:
    index = LibraryIndex(
        files=(
            facts("/l/x/x.safetensors", "x", size=1, sha256=A),
            facts("/k/x/x.safetensors", "x", size=2, sha256=A),
        )
    )

    assert find_copies(runs_of(index), ()) == Copies()


def test_files_without_a_hash_are_no_copies() -> None:
    index = LibraryIndex(files=(facts("/l/x/x.safetensors", "x"), facts("/k/x/x.safetensors", "x")))

    assert find_copies(runs_of(index), ()) == Copies()


def test_a_training_with_your_data_stays_listed() -> None:
    runs = runs_of(soba_index())
    krita = next(run for run in runs if run.folder == KRITA / "sfbrb")
    with_file_record = frozenset({krita.files[0].path})

    assert find_copies(runs, (MINE, KRITA), with_file_record).hidden == frozenset()
    record = run_record(str(KRITA / "sfbrb"), "soba")
    with_record = [Run(r.folder, r.name, r.files, record) if r is krita else r for r in runs]
    assert find_copies(with_record, (MINE, KRITA)).hidden == frozenset()


def test_in_nested_folders_the_deepest_counts() -> None:
    index = LibraryIndex(
        files=(
            facts("/l/deep/x/x.safetensors", "x", sha256=A),
            facts("/l/other/x/x.safetensors", "x", sha256=A),
        )
    )

    copies = find_copies(runs_of(index), (Path("/l/deep/"), Path("/l")))

    assert copies.hidden == {(Path("/l/other/x"), "x")}


def test_a_copy_in_the_same_folder_is_not_named_as_elsewhere() -> None:
    index = LibraryIndex(
        files=(
            facts("/l/x/x-000010.safetensors", "x", epoch=10, sha256=A),
            facts("/l/x/x.safetensors", "x", epoch=10, sha256=A),
        )
    )

    copies = find_copies(runs_of(index), (Path("/l"),))

    assert copies.of == ()
    assert copies.hidden == frozenset()


def test_a_training_copied_from_two_others_goes_when_both_come_first() -> None:
    index = LibraryIndex(
        files=(
            facts("/a/one/x-000001.safetensors", "x", epoch=1, sha256=A),
            facts("/a/two/x.safetensors", "x", epoch=2, sha256=B),
            facts("/b/x/x-000001.safetensors", "x", epoch=1, sha256=A),
            facts("/b/x/x.safetensors", "x", epoch=2, sha256=B),
        )
    )

    copies = find_copies(runs_of(index), (Path("/a"), Path("/b")))

    assert copies.hidden == {(Path("/b/x"), "x")}
