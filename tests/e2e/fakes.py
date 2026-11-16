"""Fake children for the jobs: small Python programs that speak the `--events` protocol.

A job is run through the same `run_command` as the real ones, with one of these scripts in place
of `python -m anima_merger`, so the process handling is the real one.
"""

import os
import sys
from collections.abc import Callable
from pathlib import Path

from anima_merger.jobs.events import JobEvent
from anima_merger.jobs.runner import JobResult, run_command
from anima_merger.jobs.spec import JobSpec

PREAMBLE = """
import json, os, sys, time
def ev(**fields):
    print(json.dumps({"v": 1, **fields}), flush=True)
"""

QUICK = (
    PREAMBLE
    + """
ev(type="line", stream="out", text="hello from the child")
for i in range(1, 6):
    ev(type="progress", phase="Working", done=i, total=5, unit="items")
ev(type="exit", code=0)
"""
)

BYTES = (
    PREAMBLE
    + """
ev(type="progress", phase="Writing", done=1_200_000_000, total=4_200_000_000, unit="bytes")
ev(type="line", stream="out", text="half way")
time.sleep(0.3)
ev(type="exit", code=0)
"""
)

# Writes its process id to the file in argv[1], then works for a minute.
LONG = (
    PREAMBLE
    + """
open(sys.argv[1], "w").write(str(os.getpid()))
ev(type="line", stream="out", text="started")
for i in range(600):
    ev(type="progress", phase="Working", done=i, total=600, unit="items")
    time.sleep(0.1)
ev(type="exit", code=0)
"""
)

FAILING = (
    PREAMBLE
    + """
ev(type="line", stream="out", text="about to fail")
sys.stderr.write("the file is damaged\\n")
sys.exit(1)
"""
)

# 150000 lines and 150000 progress events as fast as the pipe takes them.
FLOOD = (
    PREAMBLE
    + """
for i in range(150_000):
    ev(type="line", stream="out", text=f"line {i}")
    ev(type="progress", phase="Flood", done=i, total=150_000, unit="items")
ev(type="exit", code=0)
"""
)


def run_script(script: str) -> Callable[..., JobResult]:
    """A `run` for the worker: runs `script` as the child, with the job's own arguments after
    the command name (so `("convert", "pid-file")` gives the script `sys.argv[1] == "pid-file"`)."""

    def run(
        spec: JobSpec, *, on_event: Callable[[JobEvent], None], cancel: Callable[[], bool]
    ) -> JobResult:
        command = [sys.executable, "-I", "-c", script, *spec.args[1:]]
        return run_command(command, on_event=on_event, cancel=cancel, grace_s=3.0, drain_s=0.3)

    return run


def process_is_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
