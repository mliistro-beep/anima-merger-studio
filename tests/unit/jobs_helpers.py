"""Small helpers for the tests that run real child processes through the job runner."""

import os
import sys
import time

from anima_merger.jobs.events import JobEvent, LineEvent, RawLineEvent

PYTHON = sys.executable
GRACE_S = 0.3


class Recorder:
    def __init__(self) -> None:
        self.events: list[JobEvent] = []

    def __call__(self, event: JobEvent) -> None:
        self.events.append(event)

    def texts(self, stream: str) -> list[str]:
        return [
            e.text
            for e in self.events
            if isinstance(e, LineEvent | RawLineEvent) and e.stream == stream
        ]


def command(code: str) -> list[str]:
    return [PYTHON, "-c", code]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_dead(pid: int, seconds: float = 10.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not alive(pid):
            return True
        time.sleep(0.05)
    return False
