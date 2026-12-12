"""What the Preview page shows when a block analysis ends: the table of blocks.csv, the words."""

from pathlib import Path

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.preview.blocks_scores import CSV_HEADER
from anima_merger.viewmodel.preview_blocks_result import (
    BlocksRow,
    BlocksTableError,
    blocks_check_headline,
    blocks_queued_text,
    blocks_start_headline,
    ranked_rows,
    read_blocks_table,
    share_text,
)

TABLE = (
    CSV_HEADER
    + "\n1,ref,,,0.000,0.00,\n"
    + "2,blocks 0-6 @0,0-6,0,3.100,12.50,0.2500\n"
    + "3,blocks 7-13 @0,7-13,0,9.300,40.00,0.7500\n"
    + "4,blocks 14-20 @0,14-20,0,0.500,1.00,\n"
    + "5,off,,,12.400,52.00,1.0000\n"
)


def job(status: JobStatus, exit_code: int | None = 0) -> JobSnapshot:
    return JobSnapshot(1, "x", ("blocks",), status, exit_code=exit_code)


def test_the_table_is_read_and_ranked_by_share(tmp_path: Path) -> None:
    (tmp_path / "blocks.csv").write_text(TABLE)

    rows = read_blocks_table(tmp_path)
    ranked = ranked_rows(rows)

    assert len(rows) == 5 and rows[0].label == "ref" and rows[-1].label == "off"
    assert [row.label for row in ranked] == ["blocks 7-13 @0", "blocks 0-6 @0", "blocks 14-20 @0"]
    assert ranked[0] == BlocksRow(3, "blocks 7-13 @0", "7-13", 9.3, 40.0, 0.75)
    assert ranked[-1].share is None


def test_a_missing_table_is_said_with_its_name(tmp_path: Path) -> None:
    with pytest.raises(BlocksTableError, match="blocks.csv.*not there"):
        read_blocks_table(tmp_path)


def test_a_field_too_long_for_csv_is_refused_not_raised(tmp_path: Path) -> None:
    (tmp_path / "blocks.csv").write_text(CSV_HEADER + '\n1,"' + "x" * 200_000 + '",,,0,0,\n')

    with pytest.raises(BlocksTableError, match="blocks.csv"):
        read_blocks_table(tmp_path)


@pytest.mark.parametrize(
    "text",
    [
        "cell,label\n1,ref\n",
        CSV_HEADER + "\nx,ref,,,0,0,\n",
        CSV_HEADER + "\n1,ref,,,0,0\n",
        CSV_HEADER + "\n1,ref,,,nan,0,\n",
        CSV_HEADER + "\n1,ref,,,0,0,-1\n",
        CSV_HEADER + "\n\n1,ref,,,0,0,\n",
    ],
)
def test_a_table_that_is_not_ours_is_refused_with_its_name(tmp_path: Path, text: str) -> None:
    (tmp_path / "blocks.csv").write_text(text)

    with pytest.raises(BlocksTableError, match="blocks.csv"):
        read_blocks_table(tmp_path)


def test_a_table_too_large_is_refused(tmp_path: Path) -> None:
    (tmp_path / "blocks.csv").write_text(CSV_HEADER + "\n" + "x" * 2_000_000)

    with pytest.raises(BlocksTableError, match="blocks.csv"):
        read_blocks_table(tmp_path)


def test_the_share_is_a_percentage_or_not_known() -> None:
    assert share_text(0.756) == "76%"
    assert "not known" in share_text(None)


@pytest.mark.parametrize(
    ("snapshot", "words"),
    [
        (job(JobStatus.FINISHED), "could be made"),
        (job(JobStatus.CANCELLED, None), "cancelled"),
        (job(JobStatus.FAILED, 1), "problems below"),
        (job(JobStatus.FAILED, 2), "could not run"),
    ],
)
def test_the_check_headline(snapshot: JobSnapshot, words: str) -> None:
    assert words in blocks_check_headline(snapshot)


def test_the_start_headline(tmp_path: Path) -> None:
    sheet = tmp_path / "sheet.jpg"

    def headline(snapshot: JobSnapshot, sheets: tuple[Path, ...], resumable: bool) -> str:
        return blocks_start_headline(snapshot, tmp_path, sheets, resumable=resumable)

    assert str(tmp_path) in headline(job(JobStatus.FINISHED), (sheet,), False)
    assert "sheet" in headline(job(JobStatus.FINISHED), (), True)
    assert "Resume" in headline(job(JobStatus.CANCELLED, 130), (), True)
    assert "Resume" in headline(job(JobStatus.FAILED, 1), (), True)
    assert "Start" in headline(job(JobStatus.CANCELLED, 130), (), False)
    assert "Start" in headline(job(JobStatus.FAILED, 1), (), False)


def test_the_queued_texts() -> None:
    assert "few seconds" in blocks_queued_text(check=True, cells=6)
    assert "6" in blocks_queued_text(check=False, cells=6)


def test_a_table_that_is_not_text_is_refused(tmp_path: Path) -> None:
    (tmp_path / "blocks.csv").write_bytes(b"\xff\xfe\x00bad")

    with pytest.raises(BlocksTableError, match="blocks.csv"):
        read_blocks_table(tmp_path)
