"""`explore.txt`: only a file of this app is replaced, never one of the user."""

import stat
from pathlib import Path

import pytest

from anima_merger.preview.blocks_files import BlocksFileError
from anima_merger.preview.explore_files import EXPLORE_FILE, EXPLORE_MARK, write_explore_file

LINES = ["# cell_01.png (wseed 5)", "anima-merger merge a b --out x.safetensors"]


def test_a_new_file_starts_with_its_mark_and_is_private(tmp_path: Path) -> None:
    write_explore_file(tmp_path, LINES)

    final = tmp_path / EXPLORE_FILE
    assert final.read_text(encoding="utf-8") == "\n".join([EXPLORE_MARK, *LINES]) + "\n"
    assert stat.S_IMODE(final.stat().st_mode) == 0o600
    assert not (tmp_path / "explore.txt.partial").exists()


def test_our_own_earlier_file_is_replaced(tmp_path: Path) -> None:
    write_explore_file(tmp_path, ["# old"])

    write_explore_file(tmp_path, LINES)

    assert LINES[1] in (tmp_path / EXPLORE_FILE).read_text(encoding="utf-8")
    assert "# old" not in (tmp_path / EXPLORE_FILE).read_text(encoding="utf-8")


def test_a_file_of_the_user_is_kept_and_named(tmp_path: Path) -> None:
    final = tmp_path / EXPLORE_FILE
    final.write_text("my notes")

    with pytest.raises(BlocksFileError, match="did not make it"):
        write_explore_file(tmp_path, LINES)

    assert final.read_text() == "my notes"
