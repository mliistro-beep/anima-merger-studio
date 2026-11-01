"""Helpers shared by the CLI tests."""


class ClosedPipe:
    """A stdout whose reader went away (`| head`)."""

    def __init__(self, *, fail_on_write: bool) -> None:
        self._fail_on_write = fail_on_write

    def write(self, text: str) -> int:
        if self._fail_on_write:
            raise BrokenPipeError(32, "Broken pipe")
        return len(text)

    def flush(self) -> None:
        raise BrokenPipeError(32, "Broken pipe")

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        return 1
