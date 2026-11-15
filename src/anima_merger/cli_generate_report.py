"""What `generate` shows while the script works: the memory notes, the profile in use, the
warnings, and the step count in place on one line of the error stream (on a terminal only)."""

import sys

from anima_merger.cli import clear_progress, print_lines, progress_for
from anima_merger.cli_format import safe_text
from anima_merger.core.jobs import ProgressFn
from anima_merger.preview.run_process import (
    Event,
    Info,
    Kept,
    MergeStep,
    PartialCreated,
    ProfileTried,
    Saved,
    Step,
    Warn,
)

PHASE = "step"
MERGE_PHASE = "merge"


class Reporter:
    """Shows the events of the script; a text already said by the app is not said again.

    It holds what it must remember between events (the progress line, the texts shown): this is
    the part of the command that is state by nature, like a widget.
    """

    def __init__(self, already_said: frozenset[str] = frozenset()) -> None:
        self._said = set(already_said)
        self._progress: ProgressFn | None = progress_for(sys.stderr, PHASE)
        self._merge_progress: ProgressFn | None = progress_for(sys.stderr, MERGE_PHASE)
        self._line_open = False
        self._shown: type | None = None  # the kind of event of the open progress line
        # what the script said about its files: only this run's own files may be touched
        self.partial_created = False
        self.kept = False
        self.saved = False

    def __call__(self, event: Event) -> None:
        self._remember(event)
        if isinstance(event, Step | MergeStep):
            self._count(event)
            return
        lines = self._lines(event)
        if lines:
            self.finish()
            print_lines(lines)

    def _remember(self, event: Event) -> None:
        self.partial_created = self.partial_created or isinstance(event, PartialCreated)
        self.kept = self.kept or isinstance(event, Kept)
        self.saved = self.saved or isinstance(event, Saved)

    def _count(self, event: Step | MergeStep) -> None:
        """Show the count in place; a count of the other kind (merge, then steps) starts on a
        clean line, as its text is shorter or longer than the one before."""
        show = self._progress if isinstance(event, Step) else self._merge_progress
        if show is None:
            return
        if self._shown is not None and self._shown is not type(event):
            self.finish()
        show(event.done, event.total)
        self._line_open = True
        self._shown = type(event)

    def _lines(self, event: Event) -> list[str]:
        if isinstance(event, ProfileTried):
            return [f"Memory profile in use: {safe_text(event.name)}"]
        if not isinstance(event, Info | Warn) or event.text in self._said:
            return []
        self._said.add(event.text)
        shown = safe_text(event.text)
        return [shown if isinstance(event, Info) else f"warning: {shown}"]

    def finish(self) -> None:
        """Take the progress line off the screen, so the next line starts clean."""
        if self._line_open:
            clear_progress(sys.stderr)
            self._line_open = False
        self._shown = None
