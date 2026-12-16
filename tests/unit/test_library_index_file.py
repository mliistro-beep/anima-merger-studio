"""library.json: read back as untrusted input, written safely, never replaced when broken."""

import json
import os
from pathlib import Path

import pytest

from anima_merger.library.index_file import (
    INDEX_FILE_NAME,
    MAX_INDEX_BYTES,
    InvalidLibraryIndex,
    LibraryIndexError,
    index_lock,
    library_file,
    load_index,
    save_index,
)
from anima_merger.library.model import (
    INDEX_VERSION,
    MAX_FILES,
    CivitaiFacts,
    LibraryIndex,
    UserData,
)
from tests.unit.library_index_helpers import facts, file_record, run_record


def full_index() -> LibraryIndex:
    return LibraryIndex(
        files=(facts("/l/acl/acl.safetensors", epoch=1, triggers=("acl",), sha256="c" * 64),),
        runs=(run_record("/l/acl", data=UserData(type="style", note="two\nlines")),),
        file_data=(file_record("/l/acl/acl.safetensors", UserData(tags=("red",))),),
    )


def test_the_index_lives_in_the_data_folder(tmp_path: Path) -> None:
    assert library_file(tmp_path) == tmp_path / INDEX_FILE_NAME == tmp_path / "library.json"


def test_no_file_gives_an_empty_index(tmp_path: Path) -> None:
    assert load_index(tmp_path / "library.json") == LibraryIndex()


def test_an_index_is_written_privately_and_read_back_equal(tmp_path: Path) -> None:
    target = tmp_path / "library.json"
    old = os.umask(0)
    try:
        save_index(target, full_index())
        save_index(target, full_index())  # a replacement stays private too
    finally:
        os.umask(old)
    assert load_index(target) == full_index()
    assert target.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("{nope", "not valid JSON"),
        ("[]", "must be a JSON object"),
        (json.dumps({"files": []}), "has no version"),
        (json.dumps({"version": INDEX_VERSION, "files": [{"path": "rel"}]}), "files"),
        (json.dumps({"version": INDEX_VERSION, "extra": 1}), "extra"),
        (json.dumps({"version": 0}), "version"),
    ],
)
def test_a_damaged_index_is_an_error_that_says_what_to_do(
    tmp_path: Path, text: str, said: str
) -> None:
    target = tmp_path / "library.json"
    target.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidLibraryIndex) as caught:
        load_index(target)
    assert said in str(caught.value) and "rename" in str(caught.value)


def test_a_newer_index_asks_to_update_the_app(tmp_path: Path) -> None:
    target = tmp_path / "library.json"
    target.write_text(json.dumps({"version": INDEX_VERSION + 1}), encoding="utf-8")
    with pytest.raises(LibraryIndexError, match="newer version"):
        load_index(target)


def test_an_index_that_is_too_big_or_not_text_is_refused(tmp_path: Path) -> None:
    big = tmp_path / "big.json"
    with big.open("wb") as handle:
        handle.seek(MAX_INDEX_BYTES)
        handle.write(b" ")
    with pytest.raises(InvalidLibraryIndex, match="too big"):
        load_index(big)
    binary = tmp_path / "bin.json"
    binary.write_bytes(b"\xff\xfe")
    with pytest.raises(InvalidLibraryIndex, match="UTF-8"):
        load_index(binary)


def test_a_folder_in_place_of_the_index_cannot_be_read(tmp_path: Path) -> None:
    (tmp_path / "library.json").mkdir()
    with pytest.raises(LibraryIndexError, match="could not be read"):
        load_index(tmp_path / "library.json")


def test_a_damaged_index_is_never_overwritten(tmp_path: Path) -> None:
    target = tmp_path / "library.json"
    target.write_text("{nope", encoding="utf-8")
    with pytest.raises(InvalidLibraryIndex):
        save_index(target, LibraryIndex())
    assert target.read_text(encoding="utf-8") == "{nope"


def test_the_index_is_not_written_through_a_link(tmp_path: Path) -> None:
    real = tmp_path / "real.json"
    save_index(real, LibraryIndex())
    link = tmp_path / "library.json"
    link.symlink_to(real)
    with pytest.raises(LibraryIndexError, match="link"):
        save_index(link, LibraryIndex())


def test_the_data_folder_is_created_when_missing(tmp_path: Path) -> None:
    target = tmp_path / "new" / "library.json"
    save_index(target, LibraryIndex())
    assert load_index(target) == LibraryIndex()


def test_a_data_folder_that_cannot_be_created_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x", encoding="utf-8")
    with pytest.raises(LibraryIndexError, match="could not be created"):
        save_index(tmp_path / "file" / "library.json", LibraryIndex())


def test_an_index_over_the_limits_is_refused_before_it_is_written(tmp_path: Path) -> None:
    path = library_file(tmp_path)
    save_index(path, LibraryIndex(runs=(run_record("/l/a"),)))
    before = path.read_bytes()
    # model_copy does not validate: a scan can build an index the loader would refuse
    too_many = LibraryIndex().model_copy(
        update={"files": tuple(facts(f"/l/{n}.safetensors") for n in range(MAX_FILES + 1))}
    )

    with pytest.raises(LibraryIndexError, match="was not saved") as caught:
        save_index(path, too_many)

    assert "Remove from the Library a folder" in str(caught.value)
    assert path.read_bytes() == before


def test_a_value_json_cannot_hold_is_refused(tmp_path: Path) -> None:
    broken = LibraryIndex(
        files=(facts("/l/a.safetensors").model_copy(update={"alpha_max": float("nan")}),)
    )
    with pytest.raises(LibraryIndexError, match="was not saved"):
        save_index(library_file(tmp_path), broken)
    assert not library_file(tmp_path).exists()


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"files": [{"sha256": "XYZ"}]}, "hexadecimal"),
        ({"files": [{}, {}]}, "more than once"),
    ],
)
def test_an_index_with_a_bad_hash_or_a_file_twice_is_damaged(
    tmp_path: Path, change: dict[str, list[dict[str, str]]], problem: str
) -> None:
    path = library_file(tmp_path)
    one = facts("/l/a.safetensors").model_dump(mode="json")
    files = [one | extra for extra in change["files"]]
    path.write_text(json.dumps({"version": INDEX_VERSION, "files": files}), encoding="utf-8")
    with pytest.raises(InvalidLibraryIndex, match=problem):
        load_index(path)


def test_an_index_of_version_1_is_read_and_written_back_as_the_current_version(
    tmp_path: Path,
) -> None:
    path = library_file(tmp_path)
    path.write_text(json.dumps({"version": 1, "runs": []}), encoding="utf-8")

    index = load_index(path)
    save_index(path, index)

    assert index.version == INDEX_VERSION == 6 and index.scanned_at_ns is None
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 6


def test_civitai_answers_are_saved_and_read_back_once_per_file_and_site(tmp_path: Path) -> None:
    path = library_file(tmp_path)
    answer = CivitaiFacts(sha256="a" * 64, site="red", checked_at_ns=5, found=False)
    save_index(path, LibraryIndex(civitai=(answer,)))
    assert load_index(path).civitai == (answer,)
    path.write_text(
        json.dumps({"version": 4, "civitai": [answer.model_dump(mode="json")] * 2}),
        encoding="utf-8",
    )
    with pytest.raises(LibraryIndexError, match="Civitai answer is listed more than once"):
        load_index(path)


def test_a_lock_that_cannot_be_opened_says_what_to_do(tmp_path: Path) -> None:
    path = tmp_path / "library.json"
    (tmp_path / "library.json.lock").mkdir()

    with pytest.raises(LibraryIndexError, match="could not be locked") as caught, index_lock(path):
        raise AssertionError("not reached")

    assert "disk you may write" in str(caught.value)
