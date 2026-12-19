"""The images of Civitai: which are wanted, their size, their content, where they are saved."""

import os
from pathlib import Path

import pytest

from anima_merger.library.civitai_client import CivitaiError
from anima_merger.library.civitai_images import (
    IMAGES_PER_FILE,
    MAX_IMAGE_BYTES,
    found_answer,
    image_kind,
    images_dir_of,
    saved_images,
    sized_url,
    wanted_images,
)
from anima_merger.library.civitai_images_fetch import fetch_images, prune_images
from anima_merger.library.model import CivitaiFacts, CivitaiImage, LibraryIndex
from tests.unit.civitai_helpers import SHA

OTHER = "1" * 64
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16
JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 16
WEBP = b"RIFF\0\0\0\0WEBPVP8 " + b"\0" * 16


def short(name: str) -> str:
    """`com-0-<digest>.png` without its digest."""
    stem, kind = name.split(".", 1)
    return f"{stem.rsplit('-', 1)[0]}.{kind}"


def names(folder: Path) -> list[str]:
    return sorted(short(p.name) for p in folder.iterdir())


def image(n: int, level: int | None = 1, width: int | None = None) -> CivitaiImage:
    return CivitaiImage(
        url=f"https://image.civitai.com/k/u{n}/width=450/{n}.jpeg", level=level, width=width
    )


def answer(*images: CivitaiImage, sha: str = SHA, site: str = "com") -> CivitaiFacts:
    return CivitaiFacts(
        sha256=sha, site=site, checked_at_ns=1, found=True, model_id=1, images=images
    )


def index_of(*answers: CivitaiFacts) -> LibraryIndex:
    return LibraryIndex(civitai=answers)


def test_the_first_four_images_within_the_limit_are_wanted() -> None:
    images = (image(0, 4), image(1), image(2, None), image(3, 2), image(4), image(5), image(6))
    wanted = wanted_images(answer(*images), limit=2)
    assert [position for position, _ in wanted] == [1, 3, 4, 5]
    assert IMAGES_PER_FILE == 4 and MAX_IMAGE_BYTES == 10 * 1024 * 1024


def test_the_found_answer_is_the_one_of_civitai_com_first() -> None:
    red = answer(image(0), site="red")
    com = answer(image(1), site="com")
    gone = CivitaiFacts(sha256=OTHER, site="com", checked_at_ns=1, found=False)
    index = index_of(red, com, gone)
    assert found_answer(index, SHA) == com
    assert found_answer(index, OTHER) is None


@pytest.mark.parametrize(
    ("url", "width", "expected"),
    [
        ("https://image.civitai.com/k/u/width=2048/1.jpeg", None, "/width=1024/1.jpeg"),
        ("https://image.civitai.com/k/u/width=450/1.jpeg", None, "/width=450/1.jpeg"),
        ("https://image.civitai.com/k/u/original=true/1.jpeg", 3000, "/width=1024/1.jpeg"),
        ("https://image.civitai.com/k/u/original=true/1.jpeg", None, "/width=1024/1.jpeg"),
        ("https://image.civitai.com/k/u/original=true/1.jpeg", 800, "/original=true/1.jpeg"),
        ("https://image.civitai.com/k/u/1.jpeg", None, "/k/u/1.jpeg"),
        ("https://civitai.com/k/u/width=2048/1.jpeg", None, "/width=2048/1.jpeg"),
    ],
)
def test_a_smaller_copy_is_asked_from_the_image_server(
    url: str, width: int | None, expected: str
) -> None:
    assert sized_url(CivitaiImage(url=url, level=1, width=width)).endswith(expected)


@pytest.mark.parametrize(
    ("data", "kind"),
    [(PNG, "png"), (JPEG, "jpeg"), (WEBP, "webp"), (b"\0\0\0 ftypmp42", None), (b"", None)],
)
def test_the_content_says_the_kind_of_picture(data: bytes, kind: str | None) -> None:
    assert image_kind(data) == kind


class Server:
    def __init__(self, bodies: dict[int, bytes | None | Exception] | None = None) -> None:
        self.bodies = bodies or {}
        self.asked: list[str] = []

    def __call__(self, url: str) -> bytes | None:
        self.asked.append(url)
        n = int(url.rsplit("/", 1)[1].split(".")[0])
        body = self.bodies.get(n, PNG)
        if isinstance(body, Exception):
            raise body
        return body


def test_the_wanted_images_are_saved_in_the_folder_of_the_file(tmp_path: Path) -> None:
    index = index_of(answer(image(0), image(1, 4), image(2, 2)))
    server = Server({2: JPEG})

    outcome = fetch_images(index, (SHA,), tmp_path, limit=2, fetch=server)

    folder = images_dir_of(tmp_path, SHA)
    assert sorted(names(folder)) == ["com-0.png", "com-2.jpeg"]
    assert outcome.saved == 2 and outcome.problems == () and not outcome.stopped
    assert all("/width=450/" in url for url in server.asked)  # never a larger copy
    saved = saved_images(tmp_path, index, SHA, limit=2)
    assert [(short(s.path.name), s.level) for s in saved] == [("com-0.png", 1), ("com-2.jpeg", 2)]


def test_an_image_already_saved_is_not_asked_again(tmp_path: Path) -> None:
    index = index_of(answer(image(0)))
    fetch_images(index, (SHA,), tmp_path, limit=1, fetch=Server())
    server = Server()

    outcome = fetch_images(index, (SHA,), tmp_path, limit=1, fetch=server)

    assert server.asked == [] and outcome.saved == 0


def test_a_content_that_is_not_a_picture_is_refused_and_nothing_is_left(tmp_path: Path) -> None:
    index = index_of(answer(image(0), image(1)))
    outcome = fetch_images(index, (SHA,), tmp_path, limit=1, fetch=Server({0: b"<html>", 1: None}))
    assert outcome.saved == 0 and len(outcome.problems) == 1
    folder = images_dir_of(tmp_path, SHA)
    assert not folder.exists() or list(folder.iterdir()) == []


def test_a_failed_request_stops_and_keeps_what_was_saved(tmp_path: Path) -> None:
    index = index_of(answer(image(0), image(1), image(2)))
    server = Server({1: CivitaiError("no connection")})

    outcome = fetch_images(index, (SHA,), tmp_path, limit=1, fetch=server)

    assert outcome.stopped and outcome.saved == 1 and len(server.asked) == 2


def test_a_cancel_stops_before_the_next_image(tmp_path: Path) -> None:
    index = index_of(answer(image(0), image(1)))
    asked: list[int] = []

    def cancel() -> bool:
        asked.append(1)
        return len(asked) > 1

    outcome = fetch_images(index, (SHA,), tmp_path, limit=1, fetch=Server(), cancel=cancel)

    assert outcome.cancelled and outcome.saved == 1


def test_files_without_a_found_answer_download_nothing(tmp_path: Path) -> None:
    outcome = fetch_images(index_of(), (SHA,), tmp_path, limit=1, fetch=Server())
    assert outcome.saved == 0 and not images_dir_of(tmp_path, SHA).exists()


def test_lowering_the_limit_deletes_the_images_above_it(tmp_path: Path) -> None:
    index = index_of(answer(image(0, 1), image(1, 4)))
    fetch_images(index, (SHA,), tmp_path, limit=4, fetch=Server())

    removed = prune_images(index, tmp_path, limit=1)

    assert removed.removed == 1
    assert names(images_dir_of(tmp_path, SHA)) == ["com-0.png"]


def test_the_images_of_an_answer_gone_are_deleted(tmp_path: Path) -> None:
    index = index_of(answer(image(0)))
    fetch_images(index, (SHA,), tmp_path, limit=1, fetch=Server())
    partial = saved_images(tmp_path, index, SHA, limit=1)[0].path.with_suffix(".png.partial")
    partial.write_bytes(b"x")
    old = partial.stat().st_mtime - 3600  # left by a download that stopped long ago
    os.utime(partial, (old, old))

    removed = prune_images(index_of(), tmp_path, limit=1)

    assert removed.removed == 2 and not images_dir_of(tmp_path, SHA).exists()


def test_pruning_leaves_what_the_app_did_not_write(tmp_path: Path) -> None:
    stranger = tmp_path / "notes.txt"
    stranger.write_text("mine", encoding="utf-8")
    odd = tmp_path / SHA
    odd.mkdir()
    (odd / "mine.png").write_bytes(PNG)
    outside = tmp_path.parent / "outside.png"
    outside.write_bytes(PNG)
    os.symlink(outside, odd / f"com-0-{'a' * 8}.png")

    prune_images(index_of(), tmp_path, limit=1)

    assert stranger.exists() and (odd / "mine.png").exists() and outside.exists()
    assert not (odd / f"com-0-{'a' * 8}.png").is_symlink()  # the link goes, not what it points to


def test_a_missing_folder_prunes_nothing(tmp_path: Path) -> None:
    assert prune_images(index_of(), tmp_path / "none", limit=1).removed == 0


def test_a_saved_image_is_not_shown_for_another_image_at_its_place(tmp_path: Path) -> None:
    adult = CivitaiImage(url="https://image.civitai.com/k/r/width=450/0.jpeg", level=4)
    fetch_images(index_of(answer(adult)), (SHA,), tmp_path, limit=4, fetch=Server())
    reordered = index_of(answer(image(0, 1)))  # another image, PG, at the same place

    assert saved_images(tmp_path, reordered, SHA, limit=2) == ()
    outcome = fetch_images(reordered, (SHA,), tmp_path, limit=2, fetch=Server())
    prune_images(reordered, tmp_path, limit=2)

    assert outcome.saved == 1 and names(images_dir_of(tmp_path, SHA)) == ["com-0.png"]
    (shown,) = saved_images(tmp_path, reordered, SHA, limit=2)
    assert shown.level == 1


def test_an_image_too_large_or_refused_is_a_problem_of_that_image_only(tmp_path: Path) -> None:
    from anima_merger.library.civitai_client import CivitaiItemError

    index = index_of(answer(image(0), image(1), image(2)))
    server = Server({0: CivitaiItemError("too long"), 1: CivitaiItemError("HTTP 403")})

    outcome = fetch_images(index, (SHA,), tmp_path, limit=1, fetch=server)

    assert not outcome.stopped and outcome.saved == 1 and len(outcome.problems) == 2


def test_a_failed_write_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(fd: int, data: bytes) -> int:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "write", full)
    outcome = fetch_images(index_of(answer(image(0))), (SHA,), tmp_path, limit=1, fetch=Server())

    assert outcome.saved == 0 and "No space left" in outcome.problems[0]
    assert list(images_dir_of(tmp_path, SHA).iterdir()) == []


def test_pruning_skips_what_it_cannot_remove_and_goes_on(tmp_path: Path) -> None:
    index = index_of(answer(image(0)), answer(image(0), sha=OTHER))
    fetch_images(index, (SHA, OTHER), tmp_path, limit=1, fetch=Server())
    (images_dir_of(tmp_path, SHA) / f"com-3-{'b' * 8}.png").mkdir()  # a folder with such a name

    removed = prune_images(index_of(), tmp_path, limit=1)

    assert removed.removed == 2 and not images_dir_of(tmp_path, OTHER).exists()


def test_a_recent_partial_file_is_left_to_the_download_that_writes_it(tmp_path: Path) -> None:
    index = index_of(answer(image(0)))
    folder = images_dir_of(tmp_path, SHA)
    folder.mkdir(parents=True)
    fresh = folder / f"com-0-{'c' * 8}.png.partial"
    stale = folder / f"com-1-{'d' * 8}.png.partial"
    fresh.write_bytes(b"x")
    stale.write_bytes(b"x")
    old = fresh.stat().st_mtime - 3600
    os.utime(stale, (old, old))

    prune_images(index, tmp_path, limit=1)

    assert fresh.exists() and not stale.exists()


def test_the_saved_names_hold_the_place_of_every_image_kept() -> None:
    from anima_merger.library import civitai_images
    from anima_merger.library.model import MAX_CIVITAI_IMAGES

    for place in (0, MAX_CIVITAI_IMAGES - 1, MAX_CIVITAI_IMAGES):
        name = f"com-{place}-0123abcd.png"
        assert civitai_images._NAME.fullmatch(name) is not None
