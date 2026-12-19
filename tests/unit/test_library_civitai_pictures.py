"""The images of Civitai among the pictures of a training: after those beside the files, before
the samples; certain when Civitai gave the SHA-256 of the file; the cover takes them second."""

from pathlib import Path

from anima_merger.library.civitai_images import image_name, images_dir_of
from anima_merger.library.civitai_pictures import run_pictures
from anima_merger.library.edit import choose_cover
from anima_merger.library.model import CivitaiFacts, CivitaiImage, LibraryIndex, PictureFacts
from anima_merger.library.runs import runs_of
from anima_merger.viewmodel.library_cover import cover_of
from anima_merger.viewmodel.library_pictures import picture_caption, picture_cards
from tests.unit.library_index_helpers import SHA_A, facts

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16


class Hasher:
    def __call__(self, path: Path) -> str:
        return SHA_A


def image(n: int, level: int) -> CivitaiImage:
    return CivitaiImage(url=f"https://image.civitai.com/k/u{n}/width=450/{n}.jpeg", level=level)


def setup(
    tmp_path: Path, *, verified: bool = True, pictures: tuple[PictureFacts, ...] = ()
) -> tuple[LibraryIndex, Path]:
    lora = facts(str(tmp_path / "l" / "acl.safetensors"), sha256=SHA_A)
    images = (image(0, 1), image(1, 2), image(2, 4))
    answer = CivitaiFacts(
        sha256=SHA_A, site="com", checked_at_ns=1, found=True, verified=verified, images=images
    )
    root = tmp_path / "civitai-images"
    folder = images_dir_of(root, SHA_A)
    folder.mkdir(parents=True)
    for position, item in enumerate(images):
        (folder / image_name("com", position, item, "png")).write_bytes(PNG)
    index = LibraryIndex(files=(lora,), civitai=(answer,), pictures=pictures)
    return index, root


def test_the_saved_images_within_the_limit_show_the_file_with_their_level(
    tmp_path: Path,
) -> None:
    index, root = setup(tmp_path)
    (run,) = runs_of(index)

    found = run_pictures(index, run, root, limit=2)

    assert [(item.picture.kind, item.level, item.certain) for item in found] == [
        ("civitai", 1, True),
        ("civitai", 2, True),
    ]
    assert all(item.file == run.files[0].path for item in found)
    assert picture_caption(found[1]) == "From Civitai (civitai.com), level PG-13"
    (card, _) = picture_cards(found, run.files[0].path, all_epochs=False)
    assert "Level: PG" in card.details and "SHA-256" in card.details


def test_an_answer_without_a_sha256_to_compare_gives_probable_images(tmp_path: Path) -> None:
    index, root = setup(tmp_path, verified=False)
    (run,) = runs_of(index)
    assert not any(item.certain for item in run_pictures(index, run, root, limit=1))


def test_they_come_after_the_pictures_beside_and_before_the_samples(tmp_path: Path) -> None:
    lib = tmp_path / "l"
    beside = PictureFacts(path=lib / "acl.png", size=1, mtime_ns=1, kind="beside")
    sample = PictureFacts(
        path=lib / "sample" / "acl_e000001_00.png",
        size=1,
        mtime_ns=1,
        kind="sample",
        run_name="acl",
        epoch=1,
    )
    index, root = setup(tmp_path, pictures=(sample, beside))
    for picture in (beside, sample):
        picture.path.parent.mkdir(parents=True, exist_ok=True)
        picture.path.write_bytes(PNG)
    (run,) = runs_of(index)

    found = run_pictures(index, run, root, limit=1)

    assert [item.picture.kind for item in found] == ["beside", "civitai", "sample"]
    sample_only = index.model_copy(update={"pictures": (sample,)})
    (run,) = runs_of(sample_only)
    cover = cover_of(run, run_pictures(sample_only, run, root, limit=1))
    assert cover.picture is not None and cover.picture.picture.kind == "civitai"


def test_an_image_gone_from_the_disk_is_not_shown(tmp_path: Path) -> None:
    index, root = setup(tmp_path)
    for path in images_dir_of(root, SHA_A).iterdir():
        path.unlink()
    (run,) = runs_of(index)
    assert run_pictures(index, run, root, limit=4) == ()


def test_an_indexed_picture_gone_since_the_last_scan_is_neither_shown_nor_the_cover(
    tmp_path: Path,
) -> None:
    lib = tmp_path / "l"
    gone = PictureFacts(path=lib / "acl.png", size=1, mtime_ns=1, kind="beside")
    index, root = setup(tmp_path, pictures=(gone,))
    (run,) = runs_of(index)

    found = run_pictures(index, run, root, limit=1)

    assert [item.picture.kind for item in found] == ["civitai"]
    cover = cover_of(run, found)
    assert cover.picture is not None and cover.picture.picture.kind == "civitai"


def test_a_chosen_cover_gone_since_the_last_scan_is_said_lost(tmp_path: Path) -> None:
    lib = tmp_path / "l"
    kept = PictureFacts(path=lib / "acl.png", size=1, mtime_ns=1, kind="beside")
    index, root = setup(tmp_path, pictures=(kept,))
    lib.mkdir()
    kept.path.write_bytes(PNG)
    (run,) = runs_of(index)
    covered = choose_cover(
        index, run.files[0].path, kept.path, Hasher(), extra=run_pictures(index, run, root, 1)
    )
    kept.path.unlink()
    (run,) = runs_of(covered)

    cover = cover_of(run, run_pictures(covered, run, root, limit=1))

    assert cover.lost and not cover.chosen
    assert cover.picture is not None and cover.picture.picture.kind == "civitai"


def test_a_civitai_image_can_be_the_cover(tmp_path: Path) -> None:
    index, root = setup(tmp_path)
    (run,) = runs_of(index)
    found = run_pictures(index, run, root, limit=1)
    picture = found[0].picture.path

    covered = choose_cover(index, run.files[0].path, picture, Hasher(), extra=found)

    (record,) = covered.runs
    assert record.cover == picture
    (run,) = runs_of(covered)
    assert cover_of(run, found).chosen


def test_an_index_file_never_holds_civitai_pictures(tmp_path: Path) -> None:
    import pytest
    from pydantic import ValidationError

    picture = PictureFacts(path=tmp_path / "x.png", size=1, mtime_ns=1, kind="civitai")
    with pytest.raises(ValidationError, match="Civitai"):
        LibraryIndex(pictures=(picture,))
