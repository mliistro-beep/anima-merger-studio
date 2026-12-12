"""The check of a page's form and what it says about the buttons, shared by the operation pages.

`FormGate` owns the `DebouncedCheck` of the form (it runs off the window's thread), keeps the
problems of the last answer, shows them in the page's problem list and says why the buttons must
stay off (`blocker`): the check failed, it has not answered for the form as it is now, or the form
has problems. `changed` is emitted whenever that answer moves, so a page refreshes its buttons.
"""

from collections.abc import Callable, Hashable
from typing import cast

from PySide6.QtCore import QObject, Signal

from anima_merger.ui.debounced_check import DebouncedCheck
from anima_merger.ui.page_texts import checking_tip, fix_tip, form_unchecked_text
from anima_merger.ui.widgets.problem_list import ProblemList
from anima_merger.viewmodel.form_checks import FormProblem


class FormGate(QObject):
    changed = Signal()

    def __init__(
        self,
        snapshot: Callable[[], Hashable],
        compute: Callable[[Hashable], object],
        todo: ProblemList,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._todo = todo
        self._problems: tuple[FormProblem, ...] = ()
        self._failed = False
        self._check = DebouncedCheck(snapshot, compute, self)
        self._check.answered.connect(self._on_answered)
        self._check.failed.connect(self._on_failed)

    def invalidate(self) -> None:
        """A field changed: the answer is not valid until a new check has ended."""
        self._failed = False
        self._check.invalidate()

    def is_checking(self) -> bool:
        """Whether the form is waiting for, or running, its check (the buttons are off then)."""
        return not self._check.is_idle() or not self._check.ready()

    def problems(self) -> tuple[FormProblem, ...] | None:
        """The problems of the answer for the form as it is now, or None while there is no such
        answer (the check is waiting, running, or failed)."""
        if self._failed or not self._check.ready():
            return None
        return self._problems

    def blocker(self) -> str | None:
        """Why the buttons are off apart from a running job, or None."""
        if self._failed:
            return fix_tip()
        if not self._check.ready():
            return checking_tip()
        return fix_tip() if self._problems else None

    def problems_behind(self, blocker: str | None) -> int:
        """The problems that keep the buttons off, or 0 when `blocker` is another reason."""
        if blocker is None or blocker != self.blocker():
            return 0
        return len(self.problems() or ())

    def _on_answered(self, problems: object) -> None:
        self._problems = cast(tuple[FormProblem, ...], problems)
        self._todo.set_problems(problem.text for problem in self._problems)
        self.changed.emit()

    def _on_failed(self, _problem: object) -> None:
        self._failed = True
        self._todo.set_problems([form_unchecked_text()])
        self.changed.emit()
