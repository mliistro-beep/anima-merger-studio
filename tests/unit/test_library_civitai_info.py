"""read_civitai_infos: the .civitai.info files other programs leave beside a LoRA (M5r5)."""

import json
import os
from pathlib import Path
from typing import Any

from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.jobs import Cancelled
from anima_merger.library.civitai_info import (
    MAX_INFO_BYTES,
    info_path,
    read_civitai_infos,
)
from anima_merger.library.civitai_parse import facts_from_version, not_found
from anima_merger.library.model import LibraryIndex
from anima_merger.library.scan import scan_library
from tests.unit.civitai_helpers import OTHER_SHA, version_answer
from tests.unit.library_helpers import make_epoch


class Hasher:
    def __init__(self) -> None:
        self.paths: list[Path] = []

    def __call__(self, path: Path, **options: Any) -> str:
        self.paths.append(path)
        return sha256_of_file(path, **options)


def scanned(lib: Path) -> LibraryIndex:
    return scan_library(LibraryIndex(), [lib]).index


def write_info(lora: Path, answer: object) -> Path:
    path = info_path(lora)
    path.write_text(json.dumps(answer), encoding="utf-8")
    return path


def test_the_info_file_has_the_name_of_the_lora() -> None:
    assert info_path(Path("/l/acl-000002.safetensors")) == Path("/l/acl-000002.civitai.info")


def test_an_info_beside_a_lora_is_kept_as_a_certain_answer_from_the_file(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    sha = sha256_of_file(lora)
    info = write_info(lora, version_answer(sha))
    hasher = Hasher()

    outcome = read_civitai_infos(scanned(tmp_path), hash_file=hasher)

    (answer,) = outcome.index.civitai
    assert outcome.read == 1 and outcome.refused == () and not outcome.cancelled
    assert answer.source == "file" and answer.site == "com" and answer.verified
    assert answer.model_name == "Not Artists Styles" and answer.sha256 == sha
    assert answer.checked_at_ns == info.stat().st_mtime_ns
    assert hasher.paths == [lora]
    assert outcome.index.files[0].sha256 == sha  # kept: the next scan does not hash it again


def test_a_lora_without_an_info_is_not_hashed(tmp_path: Path) -> None:
    make_epoch(tmp_path, "acl", 1, final=True)
    hasher = Hasher()

    outcome = read_civitai_infos(scanned(tmp_path), hash_file=hasher)

    assert hasher.paths == [] and outcome.index.civitai == () and outcome.read == 0


def test_an_info_about_another_file_is_refused_and_named(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    info = write_info(lora, version_answer(OTHER_SHA))

    outcome = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file)

    assert outcome.index.civitai == () and outcome.refused == (info,)


def test_an_info_that_is_not_json_or_too_large_is_refused(tmp_path: Path) -> None:
    bad = make_epoch(tmp_path, "bad", 1, final=True)
    big = make_epoch(tmp_path, "big", 1, final=True, seed=3)
    info_path(bad).write_text("{not json", encoding="utf-8")
    with open(info_path(big), "wb") as handle:
        handle.truncate(MAX_INFO_BYTES + 1)

    outcome = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file)

    assert outcome.index.civitai == ()
    assert set(outcome.refused) == {info_path(bad), info_path(big)}


def test_a_search_that_found_the_file_wins_over_the_info(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    sha = sha256_of_file(lora)
    write_info(lora, version_answer(sha))
    searched = facts_from_version(version_answer(sha, name="Online"), sha, "com", 5)
    index = scanned(tmp_path)
    index = index.model_copy(
        update={
            "civitai": (searched,),
            "files": tuple(f.model_copy(update={"sha256": sha}) for f in index.files),
        }
    )

    outcome = read_civitai_infos(index, hash_file=sha256_of_file)

    assert outcome.index.civitai == (searched,) and outcome.read == 0


def test_an_unchanged_info_is_not_read_again(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    write_info(lora, version_answer(sha256_of_file(lora)))
    first = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file).index
    hasher = Hasher()

    again = read_civitai_infos(first, hash_file=hasher)

    assert again.index == first and again.read == 0 and hasher.paths == []


def test_a_changed_info_is_read_again(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    sha = sha256_of_file(lora)
    info = write_info(lora, version_answer(sha))
    first = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file).index
    write_info(lora, version_answer(sha, name="Second"))
    stat = info.stat()
    os.utime(info, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    again = read_civitai_infos(first, hash_file=sha256_of_file)

    assert again.read == 1 and again.index.civitai[0].version_name == "Second"


def test_the_answer_of_an_info_that_is_gone_is_dropped(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    info = write_info(lora, version_answer(sha256_of_file(lora)))
    first = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file).index
    info.unlink()

    again = read_civitai_infos(first, hash_file=sha256_of_file)

    assert again.index.civitai == ()


def test_a_cancel_stops_before_hashing(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    write_info(lora, version_answer(sha256_of_file(lora)))
    hasher = Hasher()
    index = scanned(tmp_path)

    outcome = read_civitai_infos(index, hash_file=hasher, cancel=lambda: True)

    assert outcome.cancelled and outcome.index.civitai == () and hasher.paths == []


def test_a_lora_that_cannot_be_hashed_is_refused(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    info = write_info(lora, version_answer(sha256_of_file(lora)))

    def broken(path: Path, **options: Any) -> str:
        raise OSError("gone")

    outcome = read_civitai_infos(scanned(tmp_path), hash_file=broken)

    assert outcome.refused == (info,) and outcome.index.civitai == ()


def test_the_info_file_of_an_upper_case_lora_is_found() -> None:
    assert info_path(Path("/l/acl.SAFETENSORS")) == Path("/l/acl.civitai.info")


def test_a_deeply_nested_info_is_refused_without_stopping_the_scan(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    info_path(lora).write_bytes(b"[" * 200_000)

    outcome = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file)

    assert outcome.refused == (info_path(lora),)


def test_a_pipe_named_like_an_info_file_is_refused_without_waiting(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    os.mkfifo(info_path(lora))

    outcome = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file)

    assert outcome.refused == (info_path(lora),)


def test_an_info_without_a_sha256_to_compare_is_refused(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    write_info(lora, version_answer(sha256_of_file(lora), files=[]))

    outcome = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file)

    assert outcome.index.civitai == () and outcome.refused == (info_path(lora),)


def test_an_answer_of_an_info_has_creator_and_tags_to_ask(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    write_info(lora, version_answer(sha256_of_file(lora)))

    (answer,) = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file).index.civitai

    assert not answer.model_checked  # a search of Civitai adds them, when it is on


def test_a_copy_of_the_lora_without_an_info_keeps_the_answer(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path / "a", "acl", 1, final=True)
    (tmp_path / "b").mkdir()
    copy = tmp_path / "b" / "acl.safetensors"
    copy.write_bytes(lora.read_bytes())
    write_info(lora, version_answer(sha256_of_file(lora)))
    index = scanned(tmp_path)
    index = index.model_copy(
        update={
            "files": tuple(
                f.model_copy(update={"sha256": sha256_of_file(lora)}) for f in index.files
            )
        }
    )

    first = read_civitai_infos(index, hash_file=sha256_of_file).index
    again = read_civitai_infos(first, hash_file=sha256_of_file)

    assert len(first.civitai) == 1 and again.index == first and again.read == 0


def test_a_not_found_of_a_search_gives_way_to_the_info(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    sha = sha256_of_file(lora)
    write_info(lora, version_answer(sha))
    index = scanned(tmp_path)
    index = index.model_copy(
        update={
            "civitai": (not_found(sha, "com", 5),),
            "files": tuple(f.model_copy(update={"sha256": sha}) for f in index.files),
        }
    )

    (answer,) = read_civitai_infos(index, hash_file=sha256_of_file).index.civitai

    assert answer.found and answer.source == "file"


def test_the_answer_of_an_info_whose_lora_changed_leaves(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    write_info(lora, version_answer(sha256_of_file(lora)))
    first = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file).index
    gone = first.model_copy(update={"files": ()})  # the LoRA left the Library

    again = read_civitai_infos(gone, hash_file=sha256_of_file)

    assert again.index.civitai == ()


def test_a_lora_that_changed_since_the_scan_keeps_no_hash(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    write_info(lora, version_answer(sha256_of_file(lora)))
    index = scanned(tmp_path)
    with open(lora, "ab") as handle:
        handle.write(b"more")

    outcome = read_civitai_infos(index, hash_file=sha256_of_file)

    assert outcome.index.files[0].sha256 is None and outcome.index.civitai == ()


def test_a_stop_while_hashing_keeps_the_work_done(tmp_path: Path) -> None:
    first = make_epoch(tmp_path / "a", "acl", 1, final=True)
    second = make_epoch(tmp_path / "b", "ink", 1, final=True, seed=5)
    write_info(first, version_answer(sha256_of_file(first)))
    write_info(second, version_answer(sha256_of_file(second)))
    calls: list[Path] = []

    def hasher(path: Path, **options: Any) -> str:
        calls.append(path)
        if len(calls) == 2:
            raise Cancelled
        return sha256_of_file(path, **options)

    outcome = read_civitai_infos(scanned(tmp_path), hash_file=hasher)

    assert outcome.cancelled and len(outcome.index.civitai) == 1


def test_hashing_reports_its_progress(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    write_info(lora, version_answer(sha256_of_file(lora)))
    seen: list[tuple[int, int]] = []

    read_civitai_infos(
        scanned(tmp_path), hash_file=sha256_of_file, progress=lambda d, t: seen.append((d, t))
    )

    assert seen and seen[-1][0] == seen[-1][1] == lora.stat().st_size


def test_a_lora_that_cannot_be_hashed_now_keeps_the_answer_read_before(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path, "acl", 1, final=True)
    write_info(lora, version_answer(sha256_of_file(lora)))
    first = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file).index
    unknown = first.model_copy(
        update={"files": tuple(f.model_copy(update={"sha256": None}) for f in first.files)}
    )

    def broken(path: Path, **options: Any) -> str:
        raise OSError("disk")

    again = read_civitai_infos(unknown, hash_file=broken)

    assert again.index.civitai == first.civitai  # the info is still there: not sure it left


def test_a_refused_info_of_a_copy_does_not_hide_the_info_of_another_copy(tmp_path: Path) -> None:
    lora = make_epoch(tmp_path / "a", "acl", 1, final=True)
    (tmp_path / "b").mkdir()
    copy = tmp_path / "b" / lora.name
    copy.write_bytes(lora.read_bytes())
    bad = info_path(lora)
    bad.write_text("not json", encoding="utf-8")
    write_info(copy, version_answer(sha256_of_file(lora)))

    outcome = read_civitai_infos(scanned(tmp_path), hash_file=sha256_of_file)

    assert outcome.refused == (bad,) and outcome.read == 1
    assert outcome.index.civitai[0].source == "file"
