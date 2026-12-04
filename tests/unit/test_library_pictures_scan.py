import os
from pathlib import Path

import pytest

from anima_merger.library.model import LibraryIndex, PictureFacts
from anima_merger.library.pictures_scan import MAX_DEPTH, scan_pictures
from tests.unit.library_index_helpers import facts
from tests.unit.picture_helpers import merger_texts, studio_texts, write_png


@pytest.fixture
def lib(tmp_path: Path) -> tuple[LibraryIndex, Path]:
    folder = tmp_path / "loras" / "acl"
    folder.mkdir(parents=True)
    for name in ("acl.safetensors", "acl-000002.safetensors"):
        (folder / name).write_bytes(b"x")
    index = LibraryIndex(
        files=(
            facts(str(folder / "acl.safetensors")),
            facts(str(folder / "acl-000002.safetensors"), suffix=2),
        )
    )
    return index, folder


def _kinds(index: LibraryIndex) -> dict[str, str]:
    return {item.path.name: item.kind for item in index.pictures}


def test_pictures_beside_samples_and_generated_images_are_found(
    lib: tuple[LibraryIndex, Path], tmp_path: Path
) -> None:
    index, folder = lib
    write_png(folder / "acl.preview.png")
    (folder / "acl-000002.JPG").write_bytes(b"jpeg")
    (folder / "other.png").write_bytes(b"x")
    write_png(folder / "sample" / "acl_e000002_00_20261122083834_42.png")
    write_png(folder / "sample" / "notes.png")
    write_png(folder / "sample" / "made.png", studio_texts(["acl.safetensors"]))
    images = tmp_path / "images"
    write_png(images / "2026" / "a.png", merger_texts({"acl.safetensors": None}))
    write_png(images / "plain.png")
    (images / "notes.txt").write_text("x")
    (folder / "sample" / "prompts.txt").write_text("x")

    scanned = scan_pictures(index, images)

    assert _kinds(scanned.index) == {
        "acl.preview.png": "beside",
        "acl-000002.JPG": "beside",
        "acl_e000002_00_20261122083834_42.png": "sample",
        "made.png": "generated",
        "a.png": "generated",
    }
    assert (scanned.read, scanned.reused, scanned.cancelled) == (7, 0, False)
    assert scanned.index.files == index.files


def test_unchanged_pictures_are_not_read_again(lib: tuple[LibraryIndex, Path]) -> None:
    index, folder = lib
    write_png(folder / "sample" / "acl_e000002_00_20261122083834_42.png")
    first = scan_pictures(index, None).index
    calls: list[Path] = []

    def reader(path: Path) -> dict[str, str]:
        calls.append(path)
        return {}

    again = scan_pictures(first, None, read_texts=reader)

    assert calls == [] and again.reused == 1 and again.index.pictures == first.pictures


def test_a_changed_picture_is_read_again(lib: tuple[LibraryIndex, Path]) -> None:
    index, folder = lib
    sample = write_png(folder / "sample" / "acl_e000002_00_20261122083834_42.png")
    first = scan_pictures(index, None).index
    os.utime(sample, ns=(1, 1))

    again = scan_pictures(first, None)

    assert again.read == 1 and again.index.pictures[0].mtime_ns == 1


def test_pictures_gone_leave_the_index(lib: tuple[LibraryIndex, Path]) -> None:
    index, folder = lib
    picture = write_png(folder / "acl.png")
    first = scan_pictures(index, None).index
    picture.unlink()

    assert scan_pictures(first, None).index.pictures == ()


def test_the_images_folder_is_searched_only_so_deep(
    lib: tuple[LibraryIndex, Path], tmp_path: Path
) -> None:
    index, _ = lib
    images = tmp_path / "images"
    deep = images.joinpath(*(f"d{level}" for level in range(MAX_DEPTH + 1)))
    write_png(deep / "far.png", merger_texts({"acl.safetensors": None}))
    write_png(images / "near.png", merger_texts({"acl.safetensors": None}))

    assert _kinds(scan_pictures(index, images).index) == {"near.png": "generated"}


def test_missing_or_unreadable_places_are_passed_over(
    lib: tuple[LibraryIndex, Path], tmp_path: Path
) -> None:
    index, folder = lib
    write_png(folder / "sample" / "acl_e000002_00_20261122083834_42.png")

    def broken(path: Path) -> dict[str, str]:
        raise OSError("gone")

    scanned = scan_pictures(index, tmp_path / "nowhere", read_texts=broken)

    assert scanned.index.pictures == () and not scanned.cancelled


def test_a_folder_of_the_index_that_is_gone_is_passed_over(tmp_path: Path) -> None:
    index = LibraryIndex(files=(facts(str(tmp_path / "gone" / "acl.safetensors")),))

    assert scan_pictures(index, None).index.pictures == ()


def test_a_picture_that_vanishes_before_it_is_read_is_passed_over(
    lib: tuple[LibraryIndex, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    index, folder = lib
    write_png(folder / "acl.png")
    real = os.stat

    def stat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        if str(path).endswith("acl.png"):
            raise FileNotFoundError(path)
        return real(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("anima_merger.library.pictures_scan.os.stat", stat)

    assert scan_pictures(index, None).index.pictures == ()


def test_a_picture_name_that_cannot_be_kept_is_skipped(lib: tuple[LibraryIndex, Path]) -> None:
    index, folder = lib
    (folder / "sample").mkdir()
    write_png(folder / "sample" / "bad‮_e000002_00_20261122083834_42.png")

    assert scan_pictures(index, None).index.pictures == ()


def test_a_cancelled_search_keeps_the_pictures_of_before(lib: tuple[LibraryIndex, Path]) -> None:
    index, folder = lib
    old = PictureFacts(path=folder / "old.png", size=1, mtime_ns=1, kind="beside")
    write_png(folder / "acl.png")
    seen: list[tuple[int, int]] = []

    scanned = scan_pictures(
        index.model_copy(update={"pictures": (old,)}),
        None,
        cancel=lambda: True,
        progress=lambda done, total: seen.append((done, total)),
    )

    assert scanned.cancelled and scanned.index.pictures == (old,) and seen == []


def test_progress_follows_the_pictures(lib: tuple[LibraryIndex, Path]) -> None:
    index, folder = lib
    write_png(folder / "acl.png")
    write_png(folder / "acl.preview.png")
    seen: list[tuple[int, int]] = []

    scan_pictures(index, None, progress=lambda done, total: seen.append((done, total)))

    assert seen == [(1, 2), (2, 2)]


def test_a_folder_or_a_pipe_with_a_picture_name_is_never_opened(
    lib: tuple[LibraryIndex, Path],
) -> None:
    index, folder = lib
    (folder / "acl.png").mkdir()
    (folder / "sample").mkdir()
    os.mkfifo(folder / "sample" / "acl_e000002_00_20261122083834_42.png")

    assert scan_pictures(index, None).index.pictures == ()


def test_a_picture_that_changed_role_is_read_again(
    lib: tuple[LibraryIndex, Path], tmp_path: Path
) -> None:
    index, folder = lib
    picture = write_png(folder / "acl.png", merger_texts({"acl.safetensors": None}))
    first = scan_pictures(index, None).index
    assert first.pictures[0].kind == "beside"
    alone = LibraryIndex(pictures=first.pictures)  # its LoRA left the Library

    again = scan_pictures(alone, folder)

    assert [(item.path, item.kind) for item in again.index.pictures] == [(picture, "generated")]


def test_a_preview_picture_of_a_file_whose_name_ends_in_preview_is_found(tmp_path: Path) -> None:
    folder = tmp_path / "l"
    write_png(folder / "acl.preview.png")
    index = LibraryIndex(files=(facts(str(folder / "acl.preview.safetensors")),))

    assert [item.kind for item in scan_pictures(index, None).index.pictures] == ["beside"]
