"""The merge of `generate --merge` as data: the values the app and the script agree on, and the
file that carries them from one to the other."""

import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from anima_merger.core.merge_snapshot import take_stamps
from anima_merger.preview.merge_job import (
    MAX_JOB_BYTES,
    MergeJob,
    MergeJobError,
    SourceStamp,
    create_job_file,
    merge_job_of,
    read_job_file,
    remove_job_file,
    remove_stale_job_files,
    stamps_of,
    verify_job_stamps,
)
from anima_merger.preview.request import GenerationRequest, MergeUse

A = Path("/models/a.safetensors")
B = Path("/models/b.safetensors")


def use(**changes: object) -> MergeUse:
    values: dict[str, object] = {
        "sources": (A, B),
        "method": "weighted_sum",
        "weights": "global=0.5",
    }
    return MergeUse(**(values | changes))  # type: ignore[arg-type]


def stamp(**changes: int) -> SourceStamp:
    values = {"device": 1, "inode": 2, "size": 3, "mtime_ns": 4} | changes
    return SourceStamp(**values)


def job(**changes: object) -> MergeJob:
    return merge_job_of(use(**changes), blocks=28, stamps=(stamp(), stamp(inode=9)))


def test_a_merge_use_keeps_the_sources_in_order_and_the_defaults() -> None:
    made = MergeUse(sources=(B, A), method="cosine_a")

    assert made.sources == (B, A)
    assert (made.weights, made.preset, made.random_seed) == (None, None, None)
    assert (made.low, made.high, made.new_blocks) == (None, None, "keep_a")


@pytest.mark.parametrize(
    "changes",
    [
        {"sources": (A,)},
        {"sources": tuple(Path(f"/m/{n}.safetensors") for n in range(27))},
        {"sources": (A, Path("/m/b.ckpt"))},
        {"sources": (A, Path("/m/b.SAFETENSORS"))},
        {"sources": (A, Path("relative.safetensors"))},
        {"method": "average"},
        {"preset": "nope", "weights": None},
        {"weights": "global=1", "preset": "flat"},
        {"weights": "global=1", "random_seed": 3},
        {"weights": "x" * 20_001},
        {"weights": None, "random_seed": -1},
        {"weights": None, "random_seed": 2**63},
        {"low": float("nan")},
        {"high": float("inf")},
        {"low": 11.0},
        {"new_blocks": "invent"},
        {"seed": 1},
    ],
)
def test_a_merge_use_refuses_values_it_cannot_use(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        use(**changes)


def test_a_request_may_hold_a_merge_and_has_none_by_default() -> None:
    base = {"checkpoint": A, "blocks": 28, "prompt": "p"}

    assert GenerationRequest(**base).merge is None  # type: ignore[arg-type]
    assert GenerationRequest(**base, merge=use()).merge == use()  # type: ignore[arg-type]


def test_the_job_is_the_use_and_the_block_count() -> None:
    made = job(preset="ramp_up", weights=None, low=0.1)

    assert made.blocks == 28 and made.preset == "ramp_up" and made.sources == (A, B)


def test_the_block_count_is_bounded() -> None:
    for blocks in (2, 257):
        with pytest.raises(ValidationError):
            merge_job_of(use(), blocks=blocks, stamps=(stamp(), stamp()))


def test_a_job_file_is_new_private_and_read_back_equal(tmp_path: Path) -> None:
    work = tmp_path / "work"

    path = create_job_file(work, job(random_seed=9, weights=None, low=0.2, high=0.7))

    assert path.parent == work and path.suffix == ".json"
    assert (os.stat(path).st_mode & 0o777) == 0o600
    assert read_job_file(path) == job(random_seed=9, weights=None, low=0.2, high=0.7)
    assert read_job_file(str(path)) == read_job_file(path)


def test_two_job_files_have_two_names(tmp_path: Path) -> None:
    first = create_job_file(tmp_path, job())
    second = create_job_file(tmp_path, job())

    assert first != second


def test_a_name_that_is_taken_is_never_written_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("anima_merger.preview.merge_job.secrets.token_hex", lambda _n: "fixed")
    taken = tmp_path / "merge-fixed.json"
    taken.write_text("theirs")

    with pytest.raises(MergeJobError, match="already exists"):
        create_job_file(tmp_path, job())

    assert taken.read_text() == "theirs"


def test_a_link_with_the_name_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("anima_merger.preview.merge_job.secrets.token_hex", lambda _n: "fixed")
    target = tmp_path / "target"
    (tmp_path / "merge-fixed.json").symlink_to(target)

    with pytest.raises(MergeJobError):
        create_job_file(tmp_path, job())

    assert not target.exists()


def test_a_work_folder_that_cannot_be_used_says_what_to_do(tmp_path: Path) -> None:
    blocker = tmp_path / "work"
    blocker.write_text("a file")

    with pytest.raises(MergeJobError, match="work"):
        create_job_file(blocker, job())


def test_removing_the_file_is_quiet_when_it_is_gone_and_false_when_it_cannot_be(
    tmp_path: Path,
) -> None:
    path = create_job_file(tmp_path, job())

    assert remove_job_file(path) is True and not path.exists()
    assert remove_job_file(path) is True
    folder = tmp_path / "a folder"
    folder.mkdir()
    assert remove_job_file(folder) is False


def test_the_script_side_refuses_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(MergeJobError, match="cannot be read"):
        read_job_file(tmp_path / "none.json")


def test_the_script_side_does_not_follow_a_link(tmp_path: Path) -> None:
    real = create_job_file(tmp_path, job())
    link = tmp_path / "link.json"
    link.symlink_to(real)

    with pytest.raises(MergeJobError, match="cannot be read"):
        read_job_file(link)


def test_the_script_side_refuses_a_file_that_is_too_large(tmp_path: Path) -> None:
    big = tmp_path / "big.json"
    big.write_bytes(b" " * (MAX_JOB_BYTES + 1))

    with pytest.raises(MergeJobError, match="too large"):
        read_job_file(big)


def test_the_script_side_refuses_a_folder(tmp_path: Path) -> None:
    with pytest.raises(MergeJobError, match="not a file"):
        read_job_file(tmp_path)


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"sources": []}',
        json.dumps({**job().model_dump(mode="json"), "extra": 1}),
        json.dumps({**job().model_dump(mode="json"), "random_seed": "5", "weights": None}),
        json.dumps({**job().model_dump(mode="json"), "blocks": 10**30}),
        json.dumps({**job().model_dump(mode="json"), "sources": ["/m/a.safetensors", 5]}),
        json.dumps({**job().model_dump(mode="json"), "sources": ["/m/a.safetensors", "/m/b.pt"]}),
        json.dumps({**job().model_dump(mode="json"), "method": ["weighted_sum"]}),
    ],
)
def test_the_script_side_rejects_bad_data_with_a_message(tmp_path: Path, text: str) -> None:
    path = tmp_path / "job.json"
    path.write_text(text)

    with pytest.raises(MergeJobError, match="merge request"):
        read_job_file(path)


def test_a_file_that_cannot_be_opened_for_writing_says_what_to_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> int:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("anima_merger.preview.merge_job.os.open", refuse)

    with pytest.raises(MergeJobError, match="cannot be written.*Permission denied"):
        create_job_file(tmp_path, job())


def test_a_write_that_fails_leaves_no_file_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full_disk(*_args: object, **_kwargs: object) -> object:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("anima_merger.preview.merge_job.os.fdopen", full_disk)

    with pytest.raises(MergeJobError, match="No space left"):
        create_job_file(tmp_path, job())

    assert list(tmp_path.iterdir()) == []


def test_a_read_that_fails_after_the_file_was_opened_is_a_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = create_job_file(tmp_path, job())

    def broken(*_args: object, **_kwargs: object) -> object:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr("anima_merger.preview.merge_job.os.fdopen", broken)

    with pytest.raises(MergeJobError, match="Input/output error"):
        read_job_file(path)


def test_the_job_carries_one_stamp_per_source_and_reads_them_back(tmp_path: Path) -> None:
    path = create_job_file(tmp_path, job())

    assert read_job_file(path).stamps == (stamp(), stamp(inode=9))


def test_a_job_with_a_different_number_of_stamps_than_sources_is_refused() -> None:
    with pytest.raises(ValidationError, match="one stamp per source"):
        merge_job_of(use(), blocks=28, stamps=(stamp(),))


@pytest.mark.parametrize(
    "bad",
    [
        {"size": -1},
        {"inode": -1},
        {"device": 2**64},
        {"mtime_ns": 2**64},
        {"size": "3"},
        {"size": 1.5},
        {"extra": 1},
    ],
)
def test_a_job_file_with_bad_stamps_is_rejected_with_a_message(
    tmp_path: Path, bad: dict[str, object]
) -> None:
    data = job().model_dump(mode="json")
    data["stamps"][0] = {**data["stamps"][0], **bad}
    path = tmp_path / "job.json"
    path.write_text(json.dumps(data))

    with pytest.raises(MergeJobError, match="stamps"):
        read_job_file(path)


def test_a_job_file_without_stamps_is_rejected(tmp_path: Path) -> None:
    data = job().model_dump(mode="json")
    del data["stamps"]
    path = tmp_path / "job.json"
    path.write_text(json.dumps(data))

    with pytest.raises(MergeJobError, match="stamps"):
        read_job_file(path)


def real_job(tmp_path: Path) -> MergeJob:
    paths = [tmp_path / "a.safetensors", tmp_path / "b.safetensors"]
    for path in paths:
        path.write_bytes(b"0123456789")
    return merge_job_of(use(sources=tuple(paths)), blocks=28, stamps=stamps_of(take_stamps(paths)))


def test_unchanged_sources_pass_the_check_of_the_stamps(tmp_path: Path) -> None:
    verify_job_stamps(real_job(tmp_path))


def test_a_source_that_grew_or_was_touched_or_replaced_or_removed_fails_the_check(
    tmp_path: Path,
) -> None:
    for change in ("grow", "touch", "replace", "remove"):
        folder = tmp_path / change
        folder.mkdir()
        made = real_job(folder)
        target = made.sources[1]
        if change == "grow":
            with target.open("ab") as handle:
                handle.write(b"x")
        elif change == "touch":
            info = target.stat()
            os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))
        elif change == "replace":
            copy = folder / "copy"
            copy.write_bytes(target.read_bytes())
            os.utime(copy, ns=(target.stat().st_atime_ns, target.stat().st_mtime_ns))
            os.replace(copy, target)
        else:
            os.rename(target, folder / "moved")

        with pytest.raises(MergeJobError, match="changed since the command started") as caught:
            verify_job_stamps(made)

        assert "b.safetensors" in str(caught.value) and "Run the command again" in str(caught.value)


def test_the_text_is_made_before_the_file_so_a_failure_leaves_no_empty_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(self: MergeJob, *args: object, **kwargs: object) -> str:
        raise ValueError("cannot be serialised")

    monkeypatch.setattr(MergeJob, "model_dump_json", broken)

    with pytest.raises(ValueError, match="serialised"):
        create_job_file(tmp_path, job())

    assert list(tmp_path.iterdir()) == []


def test_a_work_folder_made_by_the_job_code_is_private_whatever_the_umask(
    tmp_path: Path,
) -> None:
    old = os.umask(0)
    try:
        path = create_job_file(tmp_path / "work", job())
    finally:
        os.umask(old)

    assert (os.stat(path.parent).st_mode & 0o777) == 0o700


def test_a_fifo_in_the_place_of_the_job_does_not_block_the_script(tmp_path: Path) -> None:
    import threading

    fifo = tmp_path / "merge-fifo.json"
    os.mkfifo(fifo)
    outcome: list[BaseException] = []

    def read() -> None:
        try:
            read_job_file(fifo)
        except MergeJobError as error:
            outcome.append(error)

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    thread.join(timeout=5)

    assert not thread.is_alive(), "reading a FIFO blocked"
    assert outcome and "not a file" in str(outcome[0])


DAY = 24 * 60 * 60
NOW = 2_000_000_000.0


def aged(path: Path, age: float) -> Path:
    os.utime(path, (NOW - age, NOW - age))
    return path


def test_old_job_files_are_removed_and_nothing_else_is_touched(tmp_path: Path) -> None:
    ages = {
        "merge-old.json": DAY + 60,
        "merge-young.json": DAY - 60,
        "notes.json": 5 * DAY,
        "merge-old.txt": 5 * DAY,
    }
    for name, age in ages.items():
        (tmp_path / name).write_text("x")
        aged(tmp_path / name, age)
    folder = tmp_path / "merge-folder.json"
    folder.mkdir()
    os.utime(folder, (NOW - 5 * DAY, NOW - 5 * DAY))

    failed = remove_stale_job_files(tmp_path, now=NOW)

    assert failed == []
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "merge-folder.json",
        "merge-old.txt",
        "merge-young.json",
        "notes.json",
    ]


def test_a_link_with_the_name_of_a_job_is_neither_followed_nor_removed(tmp_path: Path) -> None:
    target = tmp_path / "precious.txt"
    target.write_text("keep")
    aged(target, 9 * DAY)
    link = tmp_path / "merge-link.json"
    link.symlink_to(target)

    assert remove_stale_job_files(tmp_path, now=NOW) == []

    assert target.read_text() == "keep" and link.is_symlink()


def test_a_missing_work_folder_has_nothing_to_remove(tmp_path: Path) -> None:
    assert remove_stale_job_files(tmp_path / "none", now=NOW) == []


def test_a_file_that_cannot_be_removed_is_reported_and_one_that_vanished_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stuck = tmp_path / "merge-stuck.json"
    gone = tmp_path / "merge-gone.json"
    for path in (stuck, gone):
        path.write_text("x")
        aged(path, 5 * DAY)
    real_unlink = os.unlink

    def unlink(path: str | os.PathLike[str], *args: object, **kwargs: object) -> None:
        if str(path).endswith("stuck.json"):
            raise PermissionError(13, "Permission denied")
        if str(path).endswith("gone.json"):
            real_unlink(path)
            raise FileNotFoundError(2, "gone meanwhile")
        real_unlink(path)

    monkeypatch.setattr("anima_merger.preview.merge_job.os.unlink", unlink)

    assert remove_stale_job_files(tmp_path, now=NOW) == [stuck]


def test_a_file_that_vanishes_before_it_is_looked_at_is_not_stale() -> None:
    from anima_merger.preview.merge_job import _is_stale

    class Vanished:
        name = "merge-1.json"

        def stat(self, *, follow_symlinks: bool) -> os.stat_result:
            raise FileNotFoundError(2, "gone")

    assert _is_stale(Vanished(), NOW) is False  # type: ignore[arg-type]
