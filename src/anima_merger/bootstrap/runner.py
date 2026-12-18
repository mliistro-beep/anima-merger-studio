"""Runs the steps of an InstallPlan one after the other and reports their output.

Standard library only, and no Qt: the launcher, the `setup` command and (from M4, in a thread)
the setup window all use it.

Each command is an argument list, never a shell, with no input and a cleaned environment
(`clean_environment`), so the result does not depend on the terminal the install was started
from. On POSIX it runs in its own session: pip and venv start children and do not forward
signals, so stopping a step signals the whole group. A step's marker is written only after the
step succeeded, so a failed or cancelled install resumes from that step with a new plan.

The run ends in exactly one way: it returns (every step done), or raises `StepFailed`,
`PlanNotReady` or `core.jobs.Cancelled`. On every way out, an interrupt (Ctrl+C) included, the
step in progress is stopped before the function returns.
"""

import os
import signal
import subprocess  # nosec B404 - running the install steps is what this module is for
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import IO, cast

from anima_merger.bootstrap.plan import InstallPlan, InstallStep
from anima_merger.bootstrap.uninstall import remove_path
from anima_merger.core.child_output import (
    CANCELLED,
    DONE,
    HELD,
    KILL_GRACE_S,
    OutputPump,
    stop_process,
)
from anima_merger.core.child_output import MAX_LINE_CHARS as MAX_LINE_CHARS
from anima_merger.core.child_output import LineSplitter as LineSplitter
from anima_merger.core.child_output import clean_line as clean_line
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.jobs import CancelFn, Cancelled
from anima_merger.core.safe_write import SafeWriteError, write_text_file

_POSIX = os.name == "posix"
_MARKER_SUFFIX = ".stamp"
# Variables that would make Python or pip behave differently from a fresh terminal.
# Variables that would make Python, pip or git behave differently from a fresh terminal. GIT_*
# matters when the setup is started from a git hook: GIT_DIR would point git at another repository.
_DROPPED_PREFIXES = ("PYTHON", "PIP_", "CONDA_", "VIRTUAL_ENV", "GIT_")
# Dropped by its prefix but kept: only where pip keeps its cache, in the data folder (M5r9b).
_KEPT = frozenset({"PIP_CACHE_DIR"})
_FORCED = {
    "PYTHONUNBUFFERED": "1",
    "PYTHONUTF8": "1",
    "PYTHONNOUSERSITE": "1",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "PIP_NO_INPUT": "1",
    # No pip.conf: an extra index configured there would change where packages come from.
    "PIP_CONFIG_FILE": os.devnull,
    "GIT_TERMINAL_PROMPT": "0",
}


class InstallError(AnimaMergerError):
    """The installation could not be completed; the message says why and what to do."""


class PlanNotReady(InstallError):
    """The plan has problems (a missing tool): nothing was run."""


class StepFailed(InstallError):
    """A step did not succeed; `exit_code` is None when its command could not even start."""

    def __init__(self, step: InstallStep, exit_code: int | None, reason: str) -> None:
        super().__init__(
            f"The step '{step.title}' {reason}. Fix what the output above says, then run the "
            "setup again: it resumes from this step"
        )
        self.step = step
        self.exit_code = exit_code


@dataclass(frozen=True)
class StepStarted:
    position: int  # from 1
    total: int
    step: InstallStep


@dataclass(frozen=True)
class OutputLine:
    text: str  # already made safe to show and to log (see `clean_line`)


Event = StepStarted | OutputLine
ReportFn = Callable[[Event], None]


def clean_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """`environment` without what would change Python, pip or git, plus what a run without a
    terminal needs (unbuffered UTF-8 output, no prompts, no pip.conf). Proxy settings, PATH
    and HOME are kept."""
    kept = {
        name: value
        for name, value in environment.items()
        if name.upper() in _KEPT or not name.upper().startswith(_DROPPED_PREFIXES)
    }
    return {**kept, **_FORCED}


def _never() -> bool:
    return False


def run_plan(
    plan: InstallPlan,
    *,
    report: ReportFn,
    cancel: CancelFn = _never,
    environment: Mapping[str, str] | None = None,
    grace_s: float = KILL_GRACE_S,
) -> None:
    """Run every step of `plan`, reporting each start and each line of output to `report`.

    `cancel()` is asked before each step and several times a second while one runs.
    """
    check_ready(plan)
    cleaned = clean_environment(os.environ if environment is None else environment)
    for index, step in enumerate(plan.steps):
        if cancel():
            raise Cancelled("the installation was cancelled")
        report(StepStarted(index + 1, len(plan.steps), step))
        _remove_first(step)
        _run_step(step, report, cancel, cleaned, grace_s)
        _write_marker(step)


def check_ready(plan: InstallPlan) -> None:
    """Raise PlanNotReady when `plan` has problems: its commands then hold placeholders."""
    if plan.problems:
        raise PlanNotReady("The installation cannot start. " + " ".join(plan.problems))


def _remove_first(step: InstallStep) -> None:
    if step.remove_first is None:
        return
    try:
        remove_path(step.remove_first)
    except OSError as exc:
        reason = (
            f"could not start: {step.remove_first} could not be deleted "
            f"({exc.strerror or exc}); close what may use it or delete it by hand"
        )
        raise StepFailed(step, None, reason) from exc


def _write_marker(step: InstallStep) -> None:
    if step.marker is None:
        return
    try:
        step.marker.parent.mkdir(parents=True, exist_ok=True)
        write_text_file(step.stamp + "\n", step.marker, suffix=_MARKER_SUFFIX, overwrite=True)
    except (OSError, SafeWriteError) as exc:
        reason = f"succeeded, but its marker could not be written ({type(exc).__name__})"
        raise StepFailed(step, 0, reason) from exc


def _run_step(
    step: InstallStep,
    report: ReportFn,
    cancel: CancelFn,
    environment: Mapping[str, str],
    grace_s: float,
) -> None:
    try:
        process = subprocess.Popen(  # nosec B603 - an argument list from the planner, no shell
            list(step.command),
            cwd=step.working_dir,
            env=dict(environment),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=_POSIX,
        )
    except OSError as exc:
        raise StepFailed(step, None, f"could not be started ({type(exc).__name__})") from exc
    pump = OutputPump([cast(IO[bytes], process.stdout)])  # opened with stdout=PIPE
    pump.start()
    outcome = None  # stays None when `report` raises or an interrupt arrives
    try:
        outcome = pump.follow(process, lambda _stream, line: report(OutputLine(line)), cancel)
        if outcome == CANCELLED:
            raise Cancelled("the installation was cancelled")
    finally:
        if outcome != DONE:  # whatever is left of the step and its children must not go on
            stop_process(
                process,
                (signal.SIGTERM,),
                grace_s if outcome == CANCELLED else 0.0,
                group=_POSIX,
                force_group=outcome == HELD,
            )
        pump.release()
    exit_code = process.wait()
    if exit_code != 0:
        raise StepFailed(step, exit_code, f"failed (exit code {exit_code})")
