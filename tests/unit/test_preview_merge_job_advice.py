"""The advice of an unreadable job file can be given by the caller (a file the user wrote)."""

from pathlib import Path

import pytest

from anima_merger.preview.merge_job import MergeJobError, read_job_bytes


def test_the_advice_of_the_caller_replaces_the_one_about_the_files_of_the_app(
    tmp_path: Path,
) -> None:
    with pytest.raises(MergeJobError) as raised:
        read_job_bytes(tmp_path / "queue.txt", 10, "the queue file", advice="Check the name")

    text = str(raised.value)
    assert "the queue file cannot be read" in text and text.endswith("Check the name")
    assert "the app makes this file" not in text


def test_the_default_advice_is_the_one_for_the_files_the_app_makes(tmp_path: Path) -> None:
    with pytest.raises(MergeJobError, match="the app makes this file"):
        read_job_bytes(tmp_path / "missing.json")
