"""Moving epochs to the trash from the Library page: the plan, the question, the move."""

from pathlib import Path

import pytest

from anima_merger.library.index_file import LibraryIndexError, load_index, save_index
from anima_merger.library.model import LibraryIndex, UserData
from anima_merger.library.runs import runs_of
from anima_merger.viewmodel.library_trash import (
    TrashOutcome,
    nothing_text,
    others_of,
    trash_end_text,
    trash_files,
    trash_plan,
    trash_question,
)
from tests.unit.library_index_helpers import facts, file_record, run_record

MB = 1_000_000


def library(
    folder: Path, *, chosen: str | None = None, data_on: Path | None = None
) -> LibraryIndex:
    files = tuple(
        facts(str(folder / f"acl-00000{n}.safetensors"), epoch=n, size=MB) for n in (1, 2)
    ) + (facts(str(folder / "acl.safetensors"), epoch=3, size=MB),)
    runs = (run_record(str(folder), chosen=chosen),) if chosen else ()
    file_data = (file_record(str(data_on), UserData(note="x")),) if data_on else ()
    return LibraryIndex(files=files, runs=runs, file_data=file_data)


def test_others_are_every_epoch_but_the_one_kept() -> None:
    (run,) = runs_of(library(Path("/l/acl")))
    assert [p.name for p in others_of(run, Path("/l/acl/acl.safetensors"))] == [
        "acl-000001.safetensors",
        "acl-000002.safetensors",
    ]


def test_the_chosen_epoch_is_kept_and_files_with_data_are_said() -> None:
    folder = Path("/l/acl")
    first = folder / "acl-000001.safetensors"
    index = library(folder, chosen="acl-000002.safetensors", data_on=first)
    (run,) = runs_of(index)

    plan = trash_plan(index, run, [*others_of(run, folder / "acl.safetensors"), Path("/x.st")])

    assert [item.path.name for item in plan.files] == ["acl-000001.safetensors"]
    assert plan.kept_chosen is not None and plan.kept_chosen.path.name == "acl-000002.safetensors"
    assert plan.with_data == plan.files and plan.size == MB
    question = trash_question(plan)
    assert question.startswith("Move 1 file (1.0 MB) to the trash?")
    assert "acl-000001.safetensors: your data on this file will wait" in question
    assert "The chosen epoch acl-000002.safetensors stays" in question
    assert "Nothing is deleted" in question


def test_nothing_to_move_says_why() -> None:
    folder = Path("/l/acl")
    index = library(folder, chosen="acl.safetensors")
    (run,) = runs_of(index)
    chosen_only = trash_plan(index, run, [folder / "acl.safetensors"])
    assert chosen_only.files == () and "is the chosen epoch" in nothing_text(chosen_only)
    assert "no other epoch" in nothing_text(trash_plan(index, run, []))
    many = trash_plan(index, run, others_of(run, folder / "acl.safetensors"))
    assert trash_question(many).startswith("Move 2 files (2.0 MB)")
    assert not many.takes_all and "leaves the Library" not in trash_question(many)
    every = trash_plan(
        LibraryIndex(files=index.files),
        runs_of(LibraryIndex(files=index.files))[0],
        [f.path for f in index.files],
    )
    assert every.takes_all and "leaves the Library" in trash_question(every)


@pytest.fixture
def on_disk(tmp_path: Path) -> tuple[Path, list[Path]]:
    folder = tmp_path / "acl"
    folder.mkdir()
    index_path = tmp_path / "library.json"
    save_index(index_path, library(folder))
    paths = [folder / name for name in ("acl-000001.safetensors", "acl-000002.safetensors")]
    for path in paths:
        path.write_bytes(b"x")
    return index_path, paths


def test_moved_files_leave_the_index(on_disk: tuple[Path, list[Path]], tmp_path: Path) -> None:
    index_path, paths = on_disk
    trashed: list[Path] = []

    def trash(path: Path) -> bool:
        trashed.append(path)
        path.rename(tmp_path / path.name)
        return True

    outcome = trash_files(index_path, [*paths, tmp_path / "gone.safetensors"], trash)

    assert trashed == paths and outcome.moved == tuple(paths)
    assert outcome.failed == (tmp_path / "gone.safetensors",)
    names = [item.path.name for item in load_index(index_path).files]
    assert names == ["acl.safetensors"] and outcome.index == load_index(index_path)
    text, error = trash_end_text(outcome)
    assert text == "2 files moved to the trash. These could not be moved: gone.safetensors."
    assert error


def test_without_a_trash_nothing_changes(on_disk: tuple[Path, list[Path]]) -> None:
    index_path, paths = on_disk
    before = index_path.read_bytes()

    outcome = trash_files(index_path, paths, lambda path: False)

    assert outcome == TrashOutcome(None, (), tuple(paths))
    assert index_path.read_bytes() == before and all(path.exists() for path in paths)
    text, error = trash_end_text(outcome)
    assert "no trash" in text and error


def test_all_moved_is_said_plainly() -> None:
    outcome = TrashOutcome(LibraryIndex(), (Path("/a"),), ())
    assert trash_end_text(outcome) == ("1 file moved to the trash.", False)


def test_only_files_the_index_still_lists_are_moved(
    on_disk: tuple[Path, list[Path]], tmp_path: Path
) -> None:
    index_path, paths = on_disk
    stranger = tmp_path / "stranger.safetensors"
    stranger.write_bytes(b"x")
    index = load_index(index_path)
    folder = paths[0].parent
    save_index(
        index_path,
        index.model_copy(update={"runs": (run_record(str(folder), chosen=paths[1].name),)}),
    )
    moved: list[Path] = []

    def trash(path: Path) -> bool:
        moved.append(path)
        return True

    outcome = trash_files(index_path, [stranger, *paths], trash)

    assert moved == [paths[0]] and outcome.failed == (stranger, paths[1])


def test_a_library_that_cannot_be_written_after_a_move_is_said(
    on_disk: tuple[Path, list[Path]], monkeypatch: pytest.MonkeyPatch
) -> None:
    index_path, paths = on_disk
    from anima_merger.viewmodel import library_trash

    def refuse(path: Path, index: LibraryIndex) -> Path:
        raise LibraryIndexError("the disk is full")

    monkeypatch.setattr(library_trash, "save_index", refuse)

    outcome = trash_files(index_path, paths[:1], lambda path: True)

    assert outcome.index is None and outcome.moved == (paths[0],)
    text, error = trash_end_text(outcome)
    assert text.startswith("1 file moved to the trash. The Library could not be updated")
    assert "the disk is full" in text and "Press Scan" in text and error
