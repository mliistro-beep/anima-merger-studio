"""What `grid` shows while the script works, and what it remembers about the files it made.

The display of the memory notes, the profile, the warnings and the step count is that of
`generate` (`cli_generate_report.Reporter`); this adds one line for each cell written
(`Cell 3/9 written: cell_03.png`), keeps track of the unfinished images, so that only the files
this run created are removed, and remembers the sheets that were written (the command shows them
after the last line about the grid). For `blocks` it also remembers the difference images, the
table of scores and the scores of each cell (shown after the sheets, ranked): at most `MAX_CELLS`
of each, and the files only when they are in the folder of the grid, if it is given.
"""

import os
from collections.abc import Mapping
from pathlib import Path

from anima_merger.cli import print_lines
from anima_merger.cli_format import safe_text
from anima_merger.cli_generate_report import Reporter
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.preview.run_process import (
    CellStart,
    DiffSaved,
    Event,
    Kept,
    PartialCreated,
    Saved,
    ScoreLine,
    ScoresSaved,
    SheetSaved,
)
from anima_merger.preview.script_run import partial_path


class GridReporter:
    """Shows the events of the grid script. `expected` are the partial files the script may say
    it created (those of the cells it was given): a file it names that is not among them is not
    one of this run's and is never removed."""

    def __init__(
        self,
        expected: frozenset[str],
        already_said: frozenset[str] = frozenset(),
        *,
        numbers: Mapping[str, int] | None = None,
        total: int = 0,
        folder: Path | None = None,
    ) -> None:
        self._inner = Reporter(already_said)
        self._expected = expected
        self._numbers = {} if numbers is None else numbers  # the image of each cell: its number
        self._total = total
        self._folder = None if folder is None else os.path.normpath(folder)
        self.sheets: list[str] = []
        self.diffs: list[str] = []
        self.tables: list[str] = []
        self.scores: list[ScoreLine] = []
        self.unfinished: set[str] = set()
        self.kept: list[str] = []
        self.saved = 0

    def __call__(self, event: Event) -> None:
        self._inner(event)
        if isinstance(event, CellStart):
            self._inner.finish()  # the steps of the next cell start on a line of their own
        elif isinstance(event, PartialCreated):
            if event.path in self._expected:
                self.unfinished.add(event.path)
        elif isinstance(event, Saved):
            self.saved += 1
            self.unfinished.discard(str(partial_path(Path(os.path.normpath(event.path)))))
            self._inner.finish()
            print_lines([self._written_line(event.path)])
        elif isinstance(event, SheetSaved):
            self.sheets.append(event.path)
        elif isinstance(event, DiffSaved):
            self._remember(self.diffs, event.path)
        elif isinstance(event, ScoresSaved):
            self._remember(self.tables, event.path)
        elif isinstance(event, ScoreLine) and len(self.scores) < MAX_CELLS:
            self.scores.append(event)
        elif isinstance(event, Kept):
            self.unfinished.discard(event.path)
            self.kept.append(event.path)

    def _remember(self, paths: list[str], path: str) -> None:
        """Keep the path of a file `blocks` says it wrote: only one in the folder of the grid
        (where it is known), and no more than a grid has cells."""
        in_folder = self._folder is None or os.path.dirname(os.path.normpath(path)) == self._folder
        if in_folder and len(paths) < MAX_CELLS:
            paths.append(path)

    def _written_line(self, path: str) -> str:
        name = safe_text(Path(path).name)
        number = self._numbers.get(os.path.normpath(path))
        if number is None:
            return f"Cell written: {name}"
        return f"Cell {number}/{self._total} written: {name}"

    def finish(self) -> None:
        self._inner.finish()
