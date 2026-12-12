"""Which History entries used a file as a source: by SHA-256 when both sides know it (certo),
else by the same path (probabile); only finished operations, and their outputs still there."""

from collections.abc import Callable
from pathlib import Path

from anima_merger.history.dependents import uses_of
from anima_merger.library.named_files import KnownFile
from tests.unit.history_helpers import entry

A = Path("/m/a.safetensors")
B = Path("/m/b.safetensors")
OUT = Path("/m/out.safetensors")


def present(*paths: Path) -> Callable[[Path], bool]:
    there = set(paths)
    return lambda path: path in there


def test_a_source_matched_by_its_hash_is_certain_even_when_moved() -> None:
    moved = Path("/elsewhere/a-renamed.safetensors")

    (use,) = uses_of((entry(1),), (KnownFile(moved, "a" * 64),), exists=present(OUT))

    assert use.path == moved
    assert use.made == (OUT,)
    assert use.gone == 0
    assert use.reliability == "certo"


def test_a_source_without_a_hash_is_matched_by_its_path_as_probable() -> None:
    (use,) = uses_of((entry(1),), (KnownFile(B, None),), exists=present(OUT))

    assert use.made == (OUT,)
    assert use.reliability == "probabile"


def test_the_library_hash_is_enough_when_the_entry_has_none() -> None:
    (use,) = uses_of((entry(1),), (KnownFile(B, "b" * 64),), exists=present(OUT))

    assert use.reliability == "probabile"  # the entry has no hash: the path only


def test_two_different_hashes_are_another_file_even_at_the_same_path() -> None:
    assert uses_of((entry(1),), (KnownFile(A, "c" * 64),), exists=present(OUT)) == ()


def test_a_file_never_used_has_no_use() -> None:
    other = Path("/m/other.safetensors")

    assert uses_of((entry(1),), (KnownFile(other, None),), exists=present(OUT)) == ()


def test_operations_that_did_not_finish_do_not_count() -> None:
    entries = (entry(1, outcome="failed", exit_code=1), entry(2, outcome="cancelled"))

    assert uses_of(entries, (KnownFile(A, "a" * 64),), exists=present(OUT)) == ()


def test_operations_whose_files_are_gone_are_counted_apart() -> None:
    other_out = Path("/m/out2.safetensors")
    entries = (entry(1), entry(2, outputs=({"path": other_out, "size": 1},)))

    (use,) = uses_of(entries, (KnownFile(A, "a" * 64),), exists=present(other_out))

    assert use.made == (other_out,)
    assert use.gone == 1


def test_a_made_file_is_named_once_newest_first() -> None:
    second = Path("/m/second.safetensors")
    entries = (
        entry(1),
        entry(2, outputs=({"path": second, "size": 1},)),
        entry(3),  # made out.safetensors again
    )

    (use,) = uses_of(entries, (KnownFile(A, "a" * 64),), exists=present(OUT, second))

    assert use.made == (OUT, second)


def test_a_made_file_that_goes_to_the_trash_too_is_not_named() -> None:
    files = (KnownFile(A, "a" * 64), KnownFile(OUT, None))

    (use,) = uses_of((entry(1),), files, exists=present(OUT))

    assert use.path == A
    assert use.made == ()
    assert use.gone == 1  # its file leaves too


def test_one_use_per_file_in_the_order_given() -> None:
    files = (KnownFile(B, None), KnownFile(A, "a" * 64))

    uses = uses_of((entry(1),), files, exists=present(OUT))

    assert [use.path for use in uses] == [B, A]


def test_a_match_by_path_in_any_entry_makes_the_use_probable() -> None:
    entries = (
        entry(1),
        entry(2, sources=({"path": A, "sha256": None},)),
    )

    (use,) = uses_of(entries, (KnownFile(A, "a" * 64),), exists=present(OUT))

    assert use.reliability == "probabile"


def test_each_made_file_is_looked_at_once() -> None:
    looked: list[Path] = []

    def exists(path: Path) -> bool:
        looked.append(path)
        return True

    files = (KnownFile(A, "a" * 64), KnownFile(B, None))

    uses_of((entry(1), entry(2)), files, exists=exists)

    assert looked == [OUT]


def test_a_file_that_cannot_be_looked_at_is_not_there(tmp_path: Path) -> None:
    out = tmp_path / "locked" / "out.safetensors"
    item = entry(1, outputs=({"path": out, "size": 1},))
    (tmp_path / "locked").mkdir(mode=0o000)
    try:
        (use,) = uses_of((item,), (KnownFile(A, "a" * 64),))
    finally:
        (tmp_path / "locked").chmod(0o700)

    assert use.made == () and use.gone == 1
