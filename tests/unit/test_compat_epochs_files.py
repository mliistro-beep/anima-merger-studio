"""The files of one training in a folder: headers only, one group or a typed error."""

from pathlib import Path

import pytest

from anima_merger.core.analyze_types import MAX_NAME_CHARS
from anima_merger.core.compat_epochs_files import MAX_FOLDER_FILES, find_epoch_files
from anima_merger.core.compat_errors import EpochFolderError
from tests.st_files import write_safetensors


def make(folder: Path, name: str, output: str | None = None) -> Path:
    meta = {} if output is None else {"ss_output_name": output}
    return write_safetensors(folder / name, {"x": ("F32", (1,))}, meta)


def test_the_files_of_one_training_are_listed_and_other_files_ignored(tmp_path: Path) -> None:
    for name in ("run-000001.safetensors", "run-000002.safetensors", "run.safetensors"):
        make(tmp_path, name, "run")
    for name in ("notes.txt", "x.ckpt", "y.pt", "z.safetensors.part0"):
        (tmp_path / name).write_bytes(b"not a model")
    group = find_epoch_files(tmp_path)
    assert group.name == "run"
    assert [h.path.name for h in group.headers] == [
        "run-000001.safetensors",
        "run-000002.safetensors",
        "run.safetensors",
    ]


def test_the_group_is_by_output_name_before_the_file_name(tmp_path: Path) -> None:
    make(tmp_path, "weird.safetensors", "run")
    make(tmp_path, "run-000001.safetensors", "run")
    assert find_epoch_files(tmp_path).name == "run"


def test_without_an_output_name_the_name_without_the_suffix_groups(tmp_path: Path) -> None:
    make(tmp_path, "a-000001.safetensors")
    make(tmp_path, "a.safetensors")
    group = find_epoch_files(tmp_path)
    assert (group.name, len(group.headers)) == ("a", 2)


def test_two_trainings_are_an_error_that_lists_them(tmp_path: Path) -> None:
    make(tmp_path, "a-000001.safetensors")
    make(tmp_path, "a.safetensors")
    make(tmp_path, "b.safetensors")
    with pytest.raises(
        EpochFolderError, match=r"'a' \(2 files\).*'b' \(1 file\).*files explicitly"
    ):
        find_epoch_files(tmp_path)


def test_a_folder_without_safetensors_files_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(EpochFolderError, match=r"no \.safetensors files"):
        find_epoch_files(tmp_path)


def test_a_path_that_is_not_a_folder_is_an_error(tmp_path: Path) -> None:
    file = make(tmp_path, "a.safetensors")
    with pytest.raises(EpochFolderError, match="not a folder"):
        find_epoch_files(file)
    with pytest.raises(EpochFolderError, match="does not exist"):
        find_epoch_files(tmp_path / "missing")


def test_sub_folders_are_not_looked_into(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    make(tmp_path / "sub", "deep.safetensors")
    make(tmp_path, "top.safetensors")
    assert [h.path.name for h in find_epoch_files(tmp_path).headers] == ["top.safetensors"]


def test_more_than_the_limit_is_refused_before_any_header_is_read(tmp_path: Path) -> None:
    for number in range(MAX_FOLDER_FILES + 1):
        (tmp_path / f"run-{number:06d}.safetensors").write_bytes(b"not a model")
    with pytest.raises(EpochFolderError) as caught:
        find_epoch_files(tmp_path)
    text = str(caught.value)
    assert f"{MAX_FOLDER_FILES + 1} .safetensors files" in text
    assert "epoch files explicitly" in text
    assert "folder of their own" in text


def test_exactly_the_limit_is_read(tmp_path: Path) -> None:
    for number in range(MAX_FOLDER_FILES):
        make(tmp_path, f"run-{number:06d}.safetensors", "run")
    assert len(find_epoch_files(tmp_path).headers) == MAX_FOLDER_FILES


def test_the_group_name_is_escaped_and_shortened_like_every_shown_name(tmp_path: Path) -> None:
    make(tmp_path, "a.safetensors", "x\\y")
    make(tmp_path, "b.safetensors", "x\\y")
    assert find_epoch_files(tmp_path).name == "x<U+005C>y"
    other = tmp_path / "long"
    other.mkdir()
    make(other, "a.safetensors", "n" * 250)
    name = find_epoch_files(other).name
    assert len(name) == MAX_NAME_CHARS
    assert "..." in name


def test_the_names_of_the_trainings_in_the_error_are_escaped_too(tmp_path: Path) -> None:
    make(tmp_path, "a.safetensors", "x\\y")
    make(tmp_path, "b.safetensors", "other")
    with pytest.raises(EpochFolderError, match=r"x<U\+005C>y"):
        find_epoch_files(tmp_path)
