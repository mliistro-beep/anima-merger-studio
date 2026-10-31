"""inspect_paths: find the files, inspect each one, report progress, honour cancel."""

import dataclasses
import os
from collections.abc import Callable
from pathlib import Path
from types import MappingProxyType

import pytest

from anima_merger.core.inspect import (
    FileKind,
    FileReport,
    InspectPathError,
    InspectResult,
    inspect_paths,
)
from anima_merger.core.jobs import Cancelled
from tests.st_files import write_raw
from tests.synthetic import write_checkpoint, write_lora


def _ckpt(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_checkpoint(path, blocks=28)


def _names(result: InspectResult) -> list[str]:
    return [r.path.name for r in result.reports]


def test_a_folder_is_scanned_recursively_in_sorted_order(tmp_path: Path) -> None:
    _ckpt(tmp_path / "b.safetensors")
    _ckpt(tmp_path / "sub" / "deeper" / "a.safetensors")
    _ckpt(tmp_path / "a.safetensors")
    result = inspect_paths([tmp_path])
    assert [r.path for r in result.reports] == sorted(r.path for r in result.reports)
    assert {r.path for r in result.reports} == {
        tmp_path / "a.safetensors",
        tmp_path / "b.safetensors",
        tmp_path / "sub" / "deeper" / "a.safetensors",
    }


def test_not_recursive_stays_in_the_folder(tmp_path: Path) -> None:
    _ckpt(tmp_path / "a.safetensors")
    _ckpt(tmp_path / "sub" / "b.safetensors")
    result = inspect_paths([tmp_path], recursive=False)
    assert _names(result) == ["a.safetensors"]


def test_only_files_named_safetensors_are_listed(tmp_path: Path) -> None:
    _ckpt(tmp_path / "ok.safetensors")
    for name in ("m.safetensors.part0", "m.safetensors.partial", "notes.txt", "m.safetensors~"):
        write_raw(tmp_path / name, b"x")
    (tmp_path / "folder.safetensors").mkdir()
    assert _names(inspect_paths([tmp_path])) == ["ok.safetensors"]


def test_a_special_file_named_like_a_model_is_not_listed(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe.safetensors")
    result = inspect_paths([tmp_path])
    assert result.reports == () and result.skipped_links == ()


def test_pickle_files_are_ignored_and_never_opened(tmp_path: Path) -> None:
    for name in ("a.ckpt", "b.pt", "c.pth", "d.bin", "E.CKPT"):
        write_raw(tmp_path / name, b"pickle")
    result = inspect_paths([tmp_path])
    assert result.reports == ()
    assert [p.name for p in result.ignored] == ["E.CKPT", "a.ckpt", "b.pt", "c.pth", "d.bin"]


def test_a_pickle_file_given_directly_is_ignored(tmp_path: Path) -> None:
    path = write_raw(tmp_path / "x.ckpt", b"pickle")
    result = inspect_paths([path])
    assert result.reports == () and result.ignored == (path,)


def test_a_file_that_is_neither_safetensors_nor_pickle_given_directly_is_refused(
    tmp_path: Path,
) -> None:
    path = write_raw(tmp_path / "notes.txt", b"x")
    with pytest.raises(InspectPathError, match="notes.txt"):
        inspect_paths([path])


def test_files_and_folders_can_be_mixed_and_duplicates_collapse(tmp_path: Path) -> None:
    path = _ckpt(tmp_path / "a.safetensors")
    result = inspect_paths([tmp_path, path, path])
    assert len(result.reports) == 1


def test_a_missing_path_is_refused_before_anything_is_scanned(tmp_path: Path) -> None:
    ok = _ckpt(tmp_path / "a.safetensors")
    calls: list[tuple[int, int]] = []
    with pytest.raises(InspectPathError, match="does not exist") as caught:
        inspect_paths([ok, tmp_path / "missing"], progress=lambda d, t: calls.append((d, t)))
    assert "missing" in str(caught.value)
    assert calls == []
    assert isinstance(caught.value, ValueError)


def test_a_path_that_is_neither_file_nor_folder_is_refused(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(InspectPathError, match="neither a file nor a folder"):
        inspect_paths([fifo])


def test_a_broken_link_given_directly_is_refused(tmp_path: Path) -> None:
    link = tmp_path / "l.safetensors"
    link.symlink_to(tmp_path / "gone")
    with pytest.raises(InspectPathError, match="does not exist"):
        inspect_paths([link])


def test_file_links_are_followed_and_deduplicated_by_the_real_file(tmp_path: Path) -> None:
    real = _ckpt(tmp_path / "real" / "a.safetensors")
    (tmp_path / "links").mkdir()
    (tmp_path / "links" / "0-first.safetensors").symlink_to(real)
    (tmp_path / "links" / "other.safetensors").symlink_to(real)
    result = inspect_paths([tmp_path])
    assert [r.path for r in result.reports] == [real]
    assert result.reports[0].kind is FileKind.CHECKPOINT


def test_a_link_to_a_file_outside_is_inspected_under_the_link_name(tmp_path: Path) -> None:
    outside = _ckpt(tmp_path / "outside" / "a.safetensors")
    scanned = tmp_path / "scanned"
    scanned.mkdir()
    (scanned / "link.safetensors").symlink_to(outside)
    result = inspect_paths([scanned])
    assert [r.path for r in result.reports] == [scanned / "link.safetensors"]


def test_a_broken_file_link_is_recorded_as_skipped(tmp_path: Path) -> None:
    link = tmp_path / "b.safetensors"
    link.symlink_to(tmp_path / "gone.safetensors")
    result = inspect_paths([tmp_path])
    assert result.reports == () and result.skipped_links == (link,)


def test_folder_links_are_not_followed_and_are_recorded(tmp_path: Path) -> None:
    _ckpt(tmp_path / "real" / "a.safetensors")
    (tmp_path / "real" / "loop").symlink_to(tmp_path, target_is_directory=True)
    (tmp_path / "alias").symlink_to(tmp_path / "real", target_is_directory=True)
    result = inspect_paths([tmp_path])
    assert len(result.reports) == 1
    assert result.skipped_links == (tmp_path / "alias", tmp_path / "real" / "loop")


def test_a_folder_link_given_directly_is_followed_once(tmp_path: Path) -> None:
    _ckpt(tmp_path / "real" / "a.safetensors")
    link = tmp_path / "alias"
    link.symlink_to(tmp_path / "real", target_is_directory=True)
    assert len(inspect_paths([link]).reports) == 1


def test_folder_links_are_not_reported_when_not_recursive(tmp_path: Path) -> None:
    (tmp_path / "alias").symlink_to(tmp_path, target_is_directory=True)
    assert inspect_paths([tmp_path], recursive=False).skipped_links == ()


@pytest.mark.skipif(os.geteuid() == 0, reason="root can list any folder")
def test_a_folder_that_cannot_be_listed_is_recorded(tmp_path: Path) -> None:
    _ckpt(tmp_path / "a.safetensors")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        result = inspect_paths([tmp_path])
    finally:
        locked.chmod(0o700)
    assert result.unreadable_folders == (locked,)
    assert len(result.reports) == 1


def test_every_file_gets_a_report_even_when_some_fail(tmp_path: Path) -> None:
    _ckpt(tmp_path / "a.safetensors")
    write_raw(tmp_path / "b.safetensors", b"garbage garbage")
    write_lora(tmp_path / "c.safetensors", blocks=28)
    result = inspect_paths([tmp_path])
    assert [r.kind for r in result.reports] == [
        FileKind.CHECKPOINT,
        FileKind.UNREADABLE,
        FileKind.LORA,
    ]


def test_counts_by_group_are_sorted_and_read_only(tmp_path: Path) -> None:
    _ckpt(tmp_path / "a.safetensors")
    _ckpt(tmp_path / "b.safetensors")
    write_raw(tmp_path / "c.safetensors", b"garbage garbage")
    write_lora(tmp_path / "d.safetensors", blocks=28)
    counts = inspect_paths([tmp_path]).counts_by_group()
    assert dict(counts) == {"checkpoint-28": 2, "kohya": 1, "unreadable": 1}
    assert list(counts) == ["checkpoint-28", "kohya", "unreadable"]
    assert isinstance(counts, MappingProxyType)


def test_an_empty_input_gives_an_empty_result() -> None:
    result = inspect_paths([])
    assert result == InspectResult((), (), (), ())
    assert dict(result.counts_by_group()) == {}


def test_the_result_is_frozen(tmp_path: Path) -> None:
    result = inspect_paths([tmp_path])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.reports = ()  # type: ignore[misc]


def test_progress_is_reported_after_each_file(tmp_path: Path) -> None:
    for name in "abc":
        _ckpt(tmp_path / f"{name}.safetensors")
    calls: list[tuple[int, int]] = []
    inspect_paths([tmp_path], progress=lambda done, total: calls.append((done, total)))
    assert calls == [(1, 3), (2, 3), (3, 3)]


def test_cancel_is_checked_before_each_file(tmp_path: Path) -> None:
    for name in "abc":
        _ckpt(tmp_path / f"{name}.safetensors")
    done: list[int] = []
    asked: list[int] = []

    def cancel() -> bool:
        asked.append(len(done))
        return len(done) == 2

    with pytest.raises(Cancelled):
        inspect_paths([tmp_path], progress=lambda d, _t: done.append(d), cancel=cancel)
    assert asked == [0, 1, 2]
    assert done == [1, 2]


def test_cancel_before_the_first_file_inspects_nothing(tmp_path: Path) -> None:
    _ckpt(tmp_path / "a.safetensors")
    calls: list[int] = []
    with pytest.raises(Cancelled):
        inspect_paths([tmp_path], progress=lambda d, _t: calls.append(d), cancel=lambda: True)
    assert calls == []


# --- on_report ---------------------------------------------------------------------------


def test_on_report_gets_each_report_in_order_before_progress(tmp_path: Path) -> None:
    for name in "abc":
        _ckpt(tmp_path / f"{name}.safetensors")
    events: list[tuple[str, object]] = []
    result = inspect_paths(
        [tmp_path],
        on_report=lambda report: events.append(("report", report.path.name)),
        progress=lambda done, total: events.append(("progress", (done, total))),
    )
    assert events == [
        ("report", "a.safetensors"),
        ("progress", (1, 3)),
        ("report", "b.safetensors"),
        ("progress", (2, 3)),
        ("report", "c.safetensors"),
        ("progress", (3, 3)),
    ]
    assert [r.path.name for r in result.reports] == [
        "a.safetensors",
        "b.safetensors",
        "c.safetensors",
    ]


def test_on_report_gets_the_very_reports_of_the_result(tmp_path: Path) -> None:
    _ckpt(tmp_path / "a.safetensors")
    write_raw(tmp_path / "b.safetensors", b"garbage garbage")
    seen: list[FileReport] = []
    result = inspect_paths([tmp_path], on_report=seen.append)
    assert tuple(seen) == result.reports


def test_cancel_after_some_reports_stops_the_stream(tmp_path: Path) -> None:
    for name in "abcd":
        _ckpt(tmp_path / f"{name}.safetensors")
    seen: list[str] = []
    with pytest.raises(Cancelled):
        inspect_paths(
            [tmp_path],
            on_report=lambda report: seen.append(report.path.name),
            cancel=lambda: len(seen) >= 2,
        )
    assert seen == ["a.safetensors", "b.safetensors"]


def test_on_report_is_not_called_when_nothing_is_found(tmp_path: Path) -> None:
    seen: list[FileReport] = []
    inspect_paths([tmp_path], on_report=seen.append)
    assert seen == []


# --- suffix case -------------------------------------------------------------------------


def test_the_safetensors_suffix_is_case_insensitive_in_folders_and_given_directly(
    tmp_path: Path,
) -> None:
    upper = _ckpt(tmp_path / "Model.SAFETENSORS")
    mixed = _ckpt(tmp_path / "sub" / "x.SafeTensors")
    assert {r.path for r in inspect_paths([tmp_path]).reports} == {upper, mixed}
    assert [r.path for r in inspect_paths([upper]).reports] == [upper]


def test_pickle_suffixes_are_ignored_in_any_case_in_folders_and_given_directly(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "f"
    folder.mkdir()
    names = ["A.CKPT", "b.Pt", "c.PTH", "d.Bin"]
    for name in names:
        write_raw(folder / name, b"pickle")
    result = inspect_paths([folder])
    assert result.reports == () and len(result.ignored) == 4
    direct = write_raw(tmp_path / "X.CKPT", b"pickle")
    result = inspect_paths([direct])
    assert result.reports == () and result.ignored == (direct,)


def test_partial_downloads_are_never_listed_in_any_case(tmp_path: Path) -> None:
    for name in ("m.SAFETENSORS.part0", "m.safetensors.PARTIAL"):
        write_raw(tmp_path / name, b"x")
    assert inspect_paths([tmp_path]).reports == ()
    with pytest.raises(InspectPathError):
        inspect_paths([tmp_path / "m.SAFETENSORS.part0"])


def test_a_walk_error_without_a_file_name_records_the_folder_being_walked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_walk(_top: Path, *, onerror: Callable[[OSError], None], **_kw: object) -> list[str]:
        onerror(OSError(13, "denied"))
        return []

    monkeypatch.setattr(os, "walk", failing_walk)
    assert inspect_paths([tmp_path]).unreadable_folders == (tmp_path,)
