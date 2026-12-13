"""The last model files chosen: kept apart from the settings, newest first, read as untrusted."""

import json
from pathlib import Path

import pytest

from anima_merger.core.errors import AnimaMergerError
from anima_merger.runtime.recent_files import (
    MAX_RECENT,
    RecentFiles,
    RecentFilesError,
    clear_recent,
    load_recent,
    recent_files_path,
    remember_file,
)


@pytest.fixture
def recent(tmp_path: Path) -> Path:
    return recent_files_path(tmp_path / "config" / "settings.json")


def test_the_list_is_a_file_of_its_own_beside_the_settings(tmp_path: Path) -> None:
    path = recent_files_path(tmp_path / "settings.json")

    assert path.parent == tmp_path and path.name != "settings.json"


def test_no_file_is_an_empty_list(recent: Path) -> None:
    assert load_recent(recent) == RecentFiles()
    assert not recent.exists()


def test_the_newest_file_comes_first_and_kinds_stay_apart(recent: Path) -> None:
    remember_file(recent, "checkpoint", Path("/m/a.safetensors"))
    remember_file(recent, "lora", Path("/l/x.safetensors"))
    remember_file(recent, "checkpoint", Path("/m/b.safetensors"))
    remember_file(recent, "checkpoint", Path("/m/a.safetensors"))

    found = load_recent(recent)

    assert found.of("checkpoint") == (Path("/m/a.safetensors"), Path("/m/b.safetensors"))
    assert found.of("lora") == (Path("/l/x.safetensors"),)


def test_only_the_last_ten_of_a_kind_are_kept(recent: Path) -> None:
    for number in range(MAX_RECENT + 3):
        remember_file(recent, "lora", Path(f"/l/{number}.safetensors"))

    found = load_recent(recent).of("lora")

    assert MAX_RECENT == 10 and len(found) == MAX_RECENT
    assert found[0].name == "12.safetensors" and found[-1].name == "3.safetensors"


def test_a_relative_path_is_kept_whole(
    recent: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    remember_file(recent, "lora", Path("x/../a.safetensors"))

    assert load_recent(recent).of("lora") == (tmp_path / "a.safetensors",)


def test_the_file_is_private_and_not_written_again_for_the_same_first_file(recent: Path) -> None:
    remember_file(recent, "lora", Path("/l/a.safetensors"))
    before = recent.stat()

    remember_file(recent, "lora", Path("/l/a.safetensors"))

    assert before.st_mode & 0o077 == 0
    assert recent.stat().st_ino == before.st_ino


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"version": 2}',
        '{"version": 1, "loras": ["relative.safetensors"]}',
        '{"version": 1, "loras": ["/a.safetensors", "/a.safetensors"]}',
        '{"version": 1, "loras": ["/a\\u202e.safetensors"]}',
        json.dumps({"version": 1, "loras": [f"/{n}.safetensors" for n in range(11)]}),
        '{"version": 1, "other": 1}',
        "[" * 100_000,
        " " * 2_000_000,
    ],
)
def test_a_damaged_list_is_told_and_never_replaced_until_it_is_cleared(
    recent: Path, text: str
) -> None:
    recent.parent.mkdir()
    recent.write_text(text, encoding="utf-8")

    with pytest.raises(RecentFilesError, match="Clear"):
        load_recent(recent)
    with pytest.raises(RecentFilesError):
        remember_file(recent, "lora", Path("/l/a.safetensors"))
    assert recent.read_text(encoding="utf-8") == text

    clear_recent(recent)
    assert load_recent(recent) == RecentFiles()


def test_bytes_that_are_not_text_and_a_folder_in_its_place_are_told(recent: Path) -> None:
    recent.parent.mkdir()
    recent.write_bytes(b"\xff\xfe")
    with pytest.raises(RecentFilesError):
        load_recent(recent)
    recent.unlink()
    recent.mkdir()
    with pytest.raises(RecentFilesError):
        load_recent(recent)
    with pytest.raises(AnimaMergerError):
        clear_recent(recent)


def test_clearing_empties_the_list_and_touches_no_model(recent: Path, tmp_path: Path) -> None:
    model = tmp_path / "a.safetensors"
    model.write_bytes(b"x")
    remember_file(recent, "lora", model)

    clear_recent(recent)

    assert load_recent(recent) == RecentFiles() and model.exists()


def test_clearing_with_no_list_writes_nothing(recent: Path) -> None:
    clear_recent(recent)

    assert not recent.parent.exists()


def test_a_path_that_cannot_be_kept_is_refused(recent: Path) -> None:
    with pytest.raises(RecentFilesError):
        remember_file(recent, "lora", Path("/l/a‮.safetensors"))


def test_a_folder_that_cannot_be_made_is_told(tmp_path: Path) -> None:
    (tmp_path / "config").write_text("a file", encoding="utf-8")

    with pytest.raises(AnimaMergerError):
        remember_file(
            recent_files_path(tmp_path / "config" / "settings.json"), "lora", Path("/a.safetensors")
        )


def test_a_folder_above_that_cannot_be_written_is_told(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    path = recent_files_path(locked / "config" / "settings.json")

    with pytest.raises(RecentFilesError, match="could not be created"):
        remember_file(path, "lora", Path("/a.safetensors"))
