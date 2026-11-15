"""What `grid` shows while the script works, and what it remembers about the files it made.

The display of the memory notes, the profile, the warnings and the step count is that of
`generate` (`cli_generate_report.Reporter`); this adds the cell that is being made and keeps
track of the unfinished images, so that only the files this run created are removed.
"""

import os
from pathlib import Path

from anima_merger.cli import print_lines
from anima_merger.cli_format import safe_text
from anima_merger.cli_generate_report import Reporter
from anima_merger.preview.run_process import CellStart, Event, Kept, PartialCreated, Saved
from anima_merger.preview.script_run import partial_path


class GridReporter:
    """Shows the events of the grid script. `expected` are the partial files the script may say
    it created (those of the cells it was given): a file it names that is not among them is not
    one of this run's and is never removed."""

    def __init__(
        self, expected: frozenset[str], already_said: frozenset[str] = frozenset()
    ) -> None:
        self._inner = Reporter(already_said)
        self._expected = expected
        self.unfinished: set[str] = set()
        self.kept: list[str] = []
        self.saved = 0

    def __call__(self, event: Event) -> None:
        self._inner(event)
        if isinstance(event, CellStart):
            self._inner.finish()
            print_lines([f"Cell {event.number}/{event.total}"])
        elif isinstance(event, PartialCreated):
            if event.path in self._expected:
                self.unfinished.add(event.path)
        elif isinstance(event, Saved):
            self.saved += 1
            self.unfinished.discard(str(partial_path(Path(os.path.normpath(event.path)))))
            self._inner.finish()
            print_lines([f"Image written: {safe_text(event.path)}"])
        elif isinstance(event, Kept):
            self.unfinished.discard(event.path)
            self.kept.append(event.path)

    def finish(self) -> None:
        self._inner.finish()
