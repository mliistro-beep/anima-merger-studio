"""Checking a model file the user points to, and whether a saved link still holds."""

import hashlib
import os
from pathlib import Path

import pytest

from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.jobs import Cancelled
from anima_merger.runtime import model_check
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.runtime.model_check import (
    FileFacts,
    ModelFileError,
    ModelState,
    file_facts,
    model_state,
    verify_model_file,
)
from anima_merger.runtime.settings import LinkedModel

CONTENT = b"tiny model bytes"
SHA = hashlib.sha256(CONTENT).hexdigest()
TINY = CatalogModel("tiny", "Tiny model", "tiny.safetensors", len(CONTENT), SHA)


def model_file(tmp_path: Path, content: bytes = CONTENT, name: str = "tiny.safetensors") -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


def link_of(path: Path) -> LinkedModel:
    info = path.stat()
    return LinkedModel(
        key="tiny", path=path, size=info.st_size, sha256=SHA, mtime_ns=info.st_mtime_ns
    )


def test_the_expected_file_becomes_a_link_with_its_size_hash_and_time(tmp_path: Path) -> None:
    path = model_file(tmp_path)

    link = verify_model_file(TINY, path)

    assert link == link_of(path)


def test_a_relative_path_is_saved_as_a_full_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_file(tmp_path)
    monkeypatch.chdir(tmp_path)

    assert verify_model_file(TINY, Path("./tiny.safetensors")).path == tmp_path / "tiny.safetensors"


def test_a_link_to_the_file_is_followed_and_kept_as_given(tmp_path: Path) -> None:
    target = model_file(tmp_path, name="real.safetensors")
    link = tmp_path / "alias.safetensors"
    link.symlink_to(target)

    assert verify_model_file(TINY, link).path == link


def test_progress_counts_the_bytes_and_cancel_stops_the_check(tmp_path: Path) -> None:
    path = model_file(tmp_path)
    seen: list[tuple[int, int]] = []

    verify_model_file(TINY, path, progress=lambda done, total: seen.append((done, total)))

    assert seen[-1] == (len(CONTENT), len(CONTENT))
    with pytest.raises(Cancelled):
        verify_model_file(TINY, path, cancel=lambda: True)


def test_a_file_of_another_size_is_refused_without_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = model_file(tmp_path, b"short")

    def never(*args: object, **kwargs: object) -> str:
        raise AssertionError("the file must not be hashed")

    monkeypatch.setattr(model_check, "sha256_of_file", never)
    with pytest.raises(ModelFileError) as caught:
        verify_model_file(TINY, path)
    text = str(caught.value)
    assert repr(str(path)) in text
    assert "5 bytes" in text
    assert f"{len(CONTENT)} bytes" in text
    assert "Tiny model" in text


def test_a_file_with_another_content_is_refused(tmp_path: Path) -> None:
    path = model_file(tmp_path, b"x" * len(CONTENT))
    with pytest.raises(ModelFileError, match="another version of the model, or it is damaged"):
        verify_model_file(TINY, path)


@pytest.mark.parametrize("name", ["tiny.ckpt", "tiny.pt", "tiny", "tiny.safetensors.bin"])
def test_only_safetensors_files_are_accepted(tmp_path: Path, name: str) -> None:
    path = model_file(tmp_path, name=name)
    with pytest.raises(ModelFileError, match=r"not a \.safetensors file"):
        verify_model_file(TINY, path)


def test_a_missing_file_a_folder_and_a_dangling_link_are_refused(tmp_path: Path) -> None:
    folder = tmp_path / "folder.safetensors"
    folder.mkdir()
    dangling = tmp_path / "dangling.safetensors"
    dangling.symlink_to(tmp_path / "nowhere")
    for path in (tmp_path / "none.safetensors", folder, dangling):
        with pytest.raises(ModelFileError, match="not found, or it is not a regular file"):
            verify_model_file(TINY, path)


def test_a_path_with_control_characters_is_refused_and_escaped(tmp_path: Path) -> None:
    path = model_file(tmp_path, name="ti\x1b[31mny.safetensors")
    with pytest.raises(ModelFileError) as caught:
        verify_model_file(TINY, path)
    assert "\x1b" not in str(caught.value)
    assert "control or invisible characters" in str(caught.value)


def test_a_file_that_changes_during_the_check_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = model_file(tmp_path)

    def hash_then_touch(file: Path, **kwargs: object) -> str:
        os.utime(file, ns=(1, 1))
        return SHA

    monkeypatch.setattr(model_check, "sha256_of_file", hash_then_touch)
    with pytest.raises(FileChanged):
        verify_model_file(TINY, path)


def test_file_facts_are_the_size_and_time_of_a_regular_file(tmp_path: Path) -> None:
    path = model_file(tmp_path)
    info = path.stat()

    assert file_facts(path) == FileFacts(info.st_size, info.st_mtime_ns)
    assert file_facts(tmp_path) is None
    assert file_facts(tmp_path / "none") is None
    assert file_facts(Path("/tmp/nul\x00byte")) is None


def test_no_link_is_a_missing_model() -> None:
    assert model_state(TINY, None, None) is ModelState.MISSING


def test_a_link_whose_file_kept_size_and_time_is_ready(tmp_path: Path) -> None:
    link = link_of(model_file(tmp_path))

    assert model_state(TINY, link, FileFacts(link.size, link.mtime_ns)) is ModelState.READY


def test_a_link_whose_file_is_gone_says_so(tmp_path: Path) -> None:
    link = link_of(model_file(tmp_path))

    assert model_state(TINY, link, None) is ModelState.FILE_GONE


@pytest.mark.parametrize("facts", [FileFacts(len(CONTENT) + 1, 7), FileFacts(len(CONTENT), 8)])
def test_a_link_whose_file_changed_must_be_checked_again(facts: FileFacts) -> None:
    link = LinkedModel(
        key="tiny", path=Path("/m/tiny.safetensors"), size=len(CONTENT), sha256=SHA, mtime_ns=7
    )

    assert model_state(TINY, link, facts) is ModelState.RECHECK


@pytest.mark.parametrize(("size", "sha"), [(len(CONTENT) + 1, SHA), (len(CONTENT), "cd" * 32)])
def test_a_link_that_is_not_the_catalog_file_must_be_checked_again(size: int, sha: str) -> None:
    # A settings file edited by hand, or written by a version of the app with another catalog.
    link = LinkedModel(
        key="tiny", path=Path("/m/tiny.safetensors"), size=size, sha256=sha, mtime_ns=7
    )

    assert model_state(TINY, link, FileFacts(size, 7)) is ModelState.RECHECK


def test_the_quick_check_gives_the_full_path_and_the_facts_without_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.runtime.model_check import check_model_candidate

    path = model_file(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(model_check, "sha256_of_file", lambda *_a, **_k: pytest.fail("hashed"))

    full, facts = check_model_candidate(TINY, Path("tiny.safetensors"))

    assert full == path
    assert facts == file_facts(path)


@pytest.mark.parametrize(
    ("name", "content", "words"),
    [
        ("tiny.ckpt", CONTENT, "not a .safetensors file"),
        ("missing.safetensors", None, "not found"),
        ("tiny.safetensors", b"x", "has 1 bytes, the model has"),
    ],
)
def test_the_quick_check_refuses_what_the_full_check_refuses_first(
    tmp_path: Path, name: str, content: bytes | None, words: str
) -> None:
    from anima_merger.runtime.model_check import check_model_candidate

    path = tmp_path / name
    if content is not None:
        path.write_bytes(content)

    with pytest.raises(ModelFileError, match=words):
        check_model_candidate(TINY, path)
