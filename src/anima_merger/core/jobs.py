"""Helpers shared by the operations that can run for a while.

An operation takes optional `progress` and `cancel` callbacks. It calls `progress(done, total)`
after each unit of work and asks `cancel()` before starting the next one; when `cancel()` says
True it raises `Cancelled`. The callbacks run on the thread of the operation: the GUI passes
thread-safe ones (see the worker) and the CLI passes its own.
"""

from collections.abc import Callable

ProgressFn = Callable[[int, int], None]  # (units done, units in total)
CancelFn = Callable[[], bool]  # True: the user asked to stop


class Cancelled(Exception):
    """The user cancelled the operation; nothing is wrong, partial results are dropped."""

    def __init__(self, message: str = "the operation was cancelled") -> None:
        super().__init__(message)
