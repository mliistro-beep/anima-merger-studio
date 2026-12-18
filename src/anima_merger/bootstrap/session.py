"""One installation from start to end: the checks before the first step, the lock, the log.

Standard library only: the `setup` command and the launcher both install through here, so they
behave the same. `prepare` holds everything that must be true before anything is run or
created; `install` then runs the plan under the lock of the data folder and saves every line in
a new log file.
"""

import os
import shlex
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from anima_merger.bootstrap.hardware import (
    Hardware,
    hardware_problems,
    hardware_warnings,
    platform_warnings,
)
from anima_merger.bootstrap.install_temp import install_temp_folder
from anima_merger.bootstrap.lock import install_lock
from anima_merger.bootstrap.plan import REQUIREMENTS_KEY, VERIFY_KEY, InstallPlan
from anima_merger.bootstrap.runner import (
    Event,
    InstallError,
    StepFailed,
    StepStarted,
    check_ready,
    clean_line,
    run_plan,
)
from anima_merger.core.jobs import CancelFn
from anima_merger.core.messages import message
from anima_merger.runtime.cache_env import cache_environment
from anima_merger.runtime.data_dir_access import prepare_data_dir
from anima_merger.runtime.paths import RuntimePaths

_LOG_NAME = "setup-%Y%m%d-%H%M%S"
_LOG_MODE = 0o600
_LOG_ATTEMPTS = 100

ShowFn = Callable[[str], None]  # one line, already safe to show


class InstallFailed(InstallError):
    """A step failed; the message names the step and the log file."""


@dataclass(frozen=True)
class InstallOutcome:
    log: Path
    gpu_check_passed: bool  # False: installed, but torch cannot use a graphics card


def prepare(
    plan: InstallPlan, paths: RuntimePaths, platform: str, hardware: Hardware
) -> tuple[str, ...]:
    """Check everything that must hold before the first step, then make the data folder ready.

    Returns the warnings to show. Raises `PlanNotReady` (a missing tool), `InstallError` (too
    little disk space) or `DataDirError` (a folder that must not be used) before anything is
    created.
    """
    check_ready(plan)
    big_install = any(step.key == REQUIREMENTS_KEY for step in plan.steps)
    problems = hardware_problems(hardware, paths.root, big_install=big_install)
    if problems:
        raise InstallError(" ".join(problems))
    warnings = platform_warnings(platform) + (hardware_warnings(hardware) if big_install else ())
    return warnings + prepare_data_dir(paths)


def event_lines(event: Event, *, with_command: bool = False) -> list[str]:
    """The lines of one event of the run; the log also gets the command of each step."""
    if not isinstance(event, StepStarted):
        return [f"    {event.text}"]
    lines = [f"[{event.position}/{event.total}] {event.step.title}"]
    if with_command:
        lines.append(f"$ {clean_line(shlex.join(event.step.command))}")
    return lines


def gpu_check_failed_lines(log: Path) -> list[str]:
    return [
        "The installation is complete, but the GPU check did not pass: torch cannot use a "
        "graphics card here (see the lines above).",
        "Merging, analysis and the other commands work; only the previews need the GPU. After "
        "fixing the driver, run 'anima-merger setup' again to repeat the check.",
        f"Log: {clean_line(str(log))}",
    ]


def _never() -> bool:
    return False


def install(
    plan: InstallPlan, paths: RuntimePaths, show: ShowFn, cancel: CancelFn = _never
) -> InstallOutcome:
    """Run `plan` in the data folder made ready by `prepare`; every line goes to `show` and to
    a new log file. Raises `InstallFailed`, `SetupAlreadyRunning` or `core.jobs.Cancelled`.
    The steps keep their caches (pip) and their temporary files in the data folder
    (`runtime.cache_env`, `bootstrap.install_temp`)."""
    with install_lock(paths):
        log_path, log = _open_log(paths)
        with log:

            def note(line: str) -> None:
                show(line)
                log.write(line + "\n")
                log.flush()

            def report(event: Event) -> None:
                for line in event_lines(event):
                    show(line)
                log.write("\n".join(event_lines(event, with_command=True)) + "\n")
                log.flush()

            try:
                with install_temp_folder(paths.temp_dir, note) as temp:
                    environment = {**os.environ, **cache_environment(paths), **temp}
                    return _run(plan, report, cancel, environment, log_path)
            except InstallError as exc:  # what the user is told is in the log too
                log.write(f"{exc}\n")
                raise


def _run(
    plan: InstallPlan,
    report: Callable[[Event], None],
    cancel: CancelFn,
    environment: dict[str, str],
    log_path: Path,
) -> InstallOutcome:
    try:
        run_plan(plan, report=report, cancel=cancel, environment=environment)
    except StepFailed as exc:
        # The check ran and said no: not a command that could not start (None), not a marker
        # that could not be written after a check that passed (0).
        if exc.step.key == VERIFY_KEY and exc.exit_code not in (None, 0):
            return InstallOutcome(log_path, gpu_check_passed=False)
        raise InstallFailed(f"{exc}. Log: {clean_line(str(log_path))}") from exc
    return InstallOutcome(log_path, gpu_check_passed=True)


def _log_stem() -> str:
    return time.strftime(_LOG_NAME)


def _open_log(paths: RuntimePaths) -> tuple[Path, TextIO]:
    """A new log file only the user can read; never an existing file, never through a link."""
    stem = _log_stem()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    for number in range(1, _LOG_ATTEMPTS + 1):
        name = f"{stem}.log" if number == 1 else f"{stem}-{number}.log"
        path = paths.logs_dir / name
        try:
            descriptor = os.open(path, flags, _LOG_MODE)
        except FileExistsError:
            continue
        return path, os.fdopen(descriptor, "w", encoding="utf-8")
    raise InstallError(
        message(
            paths.logs_dir,
            "a new log file could not be created: every name of this second is taken",
            "Run the setup again; if it happens again, look at who writes in this folder",
        )
    )
