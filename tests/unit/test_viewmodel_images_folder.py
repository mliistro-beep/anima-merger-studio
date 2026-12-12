"""What the Settings and Preview pages say about the folder of the images."""

import os
from pathlib import Path

import pytest

from anima_merger.cli_generate_context import Context
from anima_merger.core.errors import AnimaMergerError
from anima_merger.runtime.images_dir import RiskyPlace
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import Settings
from anima_merger.viewmodel import images_folder as images
from anima_merger.viewmodel.images_folder import (
    FolderUsage,
    ImagesPlace,
    folder_usage,
    in_use_text,
    old_text,
    read_folder_state,
    read_images_place,
    read_space,
    risk_text,
    target_text,
    usage_text,
)

HOME = Path("/home/u")


def place_of(tmp_path: Path, settings: Settings, pictures: Path | None = None) -> ImagesPlace:
    context = Context(settings, RuntimePaths(tmp_path / "data", pictures=pictures), ())
    return read_images_place(lambda: context)


def test_the_folder_in_use_is_the_chosen_one(tmp_path: Path) -> None:
    place = place_of(tmp_path, Settings(images_dir=tmp_path / "pics"))

    assert place.folder == tmp_path / "pics" and not place.problem
    assert str(tmp_path / "pics") in in_use_text(place) and "settings" in in_use_text(place)


def test_the_folder_in_use_is_the_default_one(tmp_path: Path) -> None:
    place = place_of(tmp_path, Settings(), tmp_path / "Pictures")

    assert place.folder is not None and place.folder.parent == tmp_path / "Pictures"
    assert "default" in in_use_text(place)


@pytest.mark.parametrize("kind", [AnimaMergerError, PermissionError])
def test_settings_that_cannot_be_read_are_said(kind: type[Exception]) -> None:
    def broken() -> Context:
        raise kind("bad settings")

    place = read_images_place(broken)

    assert place.folder is None and "bad settings" in in_use_text(place)
    assert "bad settings" in target_text(place, "")


def test_the_images_of_before_are_found_when_the_folder_is_another(tmp_path: Path) -> None:
    old = tmp_path / "data" / "generated"
    old.mkdir(parents=True)
    assert place_of(tmp_path, Settings(), tmp_path / "Pictures").old is None  # it is empty
    (old / "a.png").write_bytes(b"x")

    place = place_of(tmp_path, Settings(), tmp_path / "Pictures")

    assert place.old == old and str(old) in old_text(place)
    assert place_of(tmp_path, Settings()).old is None  # the one in use
    assert old_text(place_of(tmp_path, Settings())) == ""


def test_the_old_folder_that_cannot_be_read_is_not_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "data" / "generated").mkdir(parents=True)

    def refuse(path: object) -> object:
        raise PermissionError("no")

    monkeypatch.setattr(os, "scandir", refuse)

    assert place_of(tmp_path, Settings(), tmp_path / "Pictures").old is None


def test_the_preview_names_the_folder_or_that_of_the_file_chosen(tmp_path: Path) -> None:
    place = place_of(tmp_path, Settings(images_dir=tmp_path / "pics"))

    assert str(tmp_path / "pics") in target_text(place, "  ")
    text = target_text(place, str(tmp_path / "mine" / "a.png"))
    assert str(tmp_path / "mine") in text and "pics" not in text
    assert images.target_folder(place, "x/a.png") == Path.cwd() / "x"
    assert images.target_folder(place, "") == tmp_path / "pics"
    assert target_text(None, "") == ""


def test_the_space_counts_every_file_and_follows_no_link(tmp_path: Path) -> None:
    folder = tmp_path / "pics"
    (folder / "grid").mkdir(parents=True)
    (folder / "a.png").write_bytes(b"x" * 10)
    (folder / "grid" / "b.png").write_bytes(b"x" * 5)
    (tmp_path / "big").write_bytes(b"x" * 1000)
    (folder / "link").symlink_to(tmp_path / "big")
    (folder / "loop").symlink_to(folder, target_is_directory=True)

    assert folder_usage(folder) == FolderUsage(2, 15, complete=True)


def test_a_folder_not_made_yet_has_no_files(tmp_path: Path) -> None:
    usage = folder_usage(tmp_path / "none")

    assert usage == FolderUsage(0, 0, complete=True)
    assert "empty" in usage_text(usage)


def test_the_count_stops_at_its_limit_and_says_so(tmp_path: Path) -> None:
    for index in range(4):
        (tmp_path / f"{index}").write_bytes(b"x")

    usage = folder_usage(tmp_path, limit=2)

    assert usage.files == 2 and not usage.complete
    assert "at least 2" in usage_text(usage)


def test_a_sub_folder_that_cannot_be_read_makes_the_count_partial(tmp_path: Path) -> None:
    closed = tmp_path / "closed"
    closed.mkdir()
    (tmp_path / "a").write_bytes(b"x")
    closed.chmod(0)
    try:
        if os.access(closed, os.R_OK):
            pytest.skip("this user reads everything")
        usage = folder_usage(tmp_path)
    finally:
        closed.chmod(0o700)

    assert usage == FolderUsage(1, 1, complete=False)


def test_a_file_that_vanishes_while_counting_makes_the_count_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Gone:
        name = "a"

        def is_dir(self, *, follow_symlinks: bool) -> bool:
            return False

        def is_file(self, *, follow_symlinks: bool) -> bool:
            return True

        def stat(self, *, follow_symlinks: bool) -> os.stat_result:
            raise FileNotFoundError("gone")

    class Listing:
        def __enter__(self) -> list[Gone]:
            return [Gone()]

        def __exit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(os, "scandir", lambda _path: Listing())

    assert folder_usage(tmp_path) == FolderUsage(0, 0, complete=False)


def test_the_usage_is_said_in_words() -> None:
    assert "3 files" in usage_text(FolderUsage(3, 2_500_000, complete=True))
    assert "2.5 MB" in usage_text(FolderUsage(3, 2_500_000, complete=True))
    assert "1 file," in usage_text(FolderUsage(1, 5, complete=True))


def test_the_space_is_read_for_the_place_in_use(tmp_path: Path) -> None:
    folder = tmp_path / "pics"
    folder.mkdir()
    (folder / "a").write_bytes(b"xx")
    place = place_of(tmp_path, Settings(images_dir=folder))

    assert read_space(place) == FolderUsage(1, 2, complete=True)
    assert read_space(ImagesPlace(None, chosen=False, old=None, problem="x")) is None
    assert usage_text(None) == ""


def test_a_risky_place_is_explained(tmp_path: Path) -> None:
    def risk(folder: str) -> str:
        return risk_text(Path(folder), "linux", {}, HOME)

    assert "hidden" in risk("/home/u/.cache/x")
    assert "/home/u/.cache/x" in risk("/home/u/.cache/x")  # which folder is meant
    assert "deleted" in risk("/tmp/x")
    assert risk("/home/u/Pictures") == ""
    assert risk_text(None, "linux", {}, HOME) == ""


def test_the_default_folder_is_known_also_when_another_one_is_chosen(tmp_path: Path) -> None:
    place = place_of(tmp_path, Settings(images_dir=tmp_path / "x"), tmp_path / "Pictures")

    assert place.default == tmp_path / "Pictures" / "Anima Merger Studio"
    assert images.typed_folder(place, " ") == place.default
    assert images.typed_folder(place, "/y") == Path("/y")
    assert images.typed_folder(None, "") is None


def test_the_state_of_a_folder_is_whether_it_is_there_and_its_risk(tmp_path: Path) -> None:
    (tmp_path / ".cache").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / ".cache")

    there = read_folder_state(tmp_path / "link", "linux", {}, tmp_path)
    gone = read_folder_state(Path("/home/u/gone"), "linux", {}, HOME)

    assert there.exists and there.risk is RiskyPlace.CACHE
    assert not gone.exists and gone.risk is None


def test_a_choice_not_saved_is_explained_with_the_folder_still_in_use(tmp_path: Path) -> None:
    place = place_of(tmp_path, Settings(images_dir=tmp_path / "pics"))

    assert images.is_pending("/new", None) and images.is_pending("", Path("/old"))
    assert not images.is_pending("", None) and not images.is_pending("/old/", Path("/old"))
    assert str(tmp_path / "pics") in images.pending_text(place)
    assert "Not saved yet" in images.pending_text(None)
    assert not images.is_pending("/a/b/../c", Path("/a/c"))
    assert "/new" in images.unsaved_text("/new") and "default" in images.unsaved_text(" ")


def test_a_refused_choice_is_not_said_to_be_one_save_away(tmp_path: Path) -> None:
    place = place_of(tmp_path, Settings(images_dir=tmp_path / "pics"))

    for text in (
        images.pending_text(place, refused=True),
        images.pending_text(None, refused=True),
        images.unsaved_text("/new", refused=True),
    ):
        assert "cannot be used" in text and "press Save" not in text


def test_a_folder_inside_generated_is_not_an_earlier_one(tmp_path: Path) -> None:
    mine = tmp_path / "data" / "generated" / "mine"
    mine.mkdir(parents=True)

    assert place_of(tmp_path, Settings(images_dir=mine)).old is None


def test_the_space_of_a_folder_that_is_not_there_is_not_said(tmp_path: Path) -> None:
    assert read_space(place_of(tmp_path, Settings(images_dir=tmp_path / "gone"))) is None
