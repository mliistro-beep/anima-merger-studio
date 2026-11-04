"""The destination checks of a merge live in the core, so every frontend gets them."""

import os
from pathlib import Path

import pytest

from anima_merger.core.merge_ckpt import check_merge, check_merge_destination, merge_checkpoints
from anima_merger.core.safe_write import SafeWriteError
from anima_merger.core.safety import Code
from tests.unit.merge_helpers import ckpt, request_for

NOT_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")


@pytest.fixture
def pair(tmp_path: Path) -> list[Path]:
    folder = tmp_path / "in"
    folder.mkdir()
    return [ckpt(folder, "a.safetensors", seed=1), ckpt(folder, "b.safetensors", seed=2)]


@pytest.fixture
def out_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "out"
    folder.mkdir()
    return folder


def test_a_good_destination_returns_its_absolute_path(pair: list[Path], out_dir: Path) -> None:
    dest = out_dir / "o.safetensors"
    assert check_merge_destination(request_for(pair), dest) == dest


def test_a_source_an_existing_file_and_a_bad_name_are_refused(
    pair: list[Path], out_dir: Path
) -> None:
    request = request_for(pair)
    with pytest.raises(SafeWriteError, match="input files"):
        check_merge_destination(request, pair[0])
    existing = out_dir / "o.safetensors"
    existing.write_bytes(b"x")
    with pytest.raises(SafeWriteError, match="models are never overwritten"):
        check_merge_destination(request, existing)
    with pytest.raises(SafeWriteError, match=r"\.safetensors"):
        check_merge_destination(request, out_dir / "o.bin")


@NOT_ROOT
def test_a_folder_that_cannot_be_written_is_refused_as_an_early_warning(
    pair: list[Path], out_dir: Path
) -> None:
    out_dir.chmod(0o500)
    try:
        with pytest.raises(SafeWriteError, match="not writable"):
            check_merge_destination(request_for(pair), out_dir / "o.safetensors")
    finally:
        out_dir.chmod(0o700)


def test_check_merge_with_a_destination_reports_its_problem_as_an_error_finding(
    pair: list[Path], out_dir: Path
) -> None:
    existing = out_dir / "o.safetensors"
    existing.write_bytes(b"x")
    report = check_merge(request_for(pair), existing)
    (finding,) = report.errors
    assert finding.code is Code.DESTINATION_REFUSED
    assert "models are never overwritten" in finding.message
    assert not check_merge(request_for(pair), out_dir / "new.safetensors").has_errors
    assert not check_merge(request_for(pair)).has_errors  # no destination: nothing to check


@NOT_ROOT
def test_merge_checkpoints_refuses_an_unwritable_folder_before_any_work(
    pair: list[Path], out_dir: Path
) -> None:
    out_dir.chmod(0o500)
    try:
        with pytest.raises(SafeWriteError, match="not writable"):
            merge_checkpoints(request_for(pair), out_dir / "o.safetensors", protected=[])
    finally:
        out_dir.chmod(0o700)
    assert list(out_dir.iterdir()) == []
