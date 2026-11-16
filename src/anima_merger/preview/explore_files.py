"""`explore.txt`, the file `explore` writes in the folder of the cells: for each cell, the
command that saves its merge.

It is written as `explore.txt.partial` and given its name when complete, by the same code as the
files of `blocks` (`blocks_files.py`): a second run replaces what this app wrote before, never a
file of the user with that name. A file of ours is told by its first line, `EXPLORE_MARK`.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.preview.blocks_files import FileKind, write_file

EXPLORE_FILE = "explore.txt"
EXPLORE_MARK = "# Anima Merger Studio explore: the command that saves the merge of each cell"
_MARK_BYTES = EXPLORE_MARK.encode()
EXPLORE_KIND = FileKind("list of commands", lambda head: head.startswith(_MARK_BYTES))


def write_explore_file(folder: Path, lines: Sequence[str]) -> None:
    """Write `lines` under the mark as `explore.txt` in `folder`; BlocksFileError when a file or
    folder that this app did not make is in the way, or the file cannot be written."""
    data = "\n".join([EXPLORE_MARK, *lines]) + "\n"
    write_file(folder / EXPLORE_FILE, data.encode(), EXPLORE_KIND)
