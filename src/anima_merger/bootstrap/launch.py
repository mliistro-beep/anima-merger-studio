"""What `launcher.py` does: make the runtime complete, then start the app from its venv.

Standard library only: it runs with the system Python, before the venv exists. The settings
file is read here without pydantic, only for the data folder (`saved_data_dir`); the app, once
started from the venv, reads it again in full.

The app is told the folder of the launcher (ANIMA_MERGER_HOME): it keeps all it writes in `data`
there (r9a). When that is the data folder, a folder of the app that cannot be written stops the
launch with what to do, before anything is made: the app never falls back to hidden folders.
The app, and every process it starts, keeps the caches of its tools in the data folder too
(`runtime.cache_env`, M5r9b).

On the first start from the app folder, the data of an earlier version kept in the folders
of the system are copied in, or left, as the user answers (`bootstrap.old_data_prompt`, M5r9c);
the launcher's own options for them (--move-old-data, --start-fresh, --remove-old-data) come
first among the arguments and are not passed to the app. --uninstall removes the app and all
it wrote, after the word "delete" is typed (`bootstrap.uninstall`, M5r9d).

The GPU check alone never starts an installation: on a machine without a usable graphics card
it fails every time, and the app must start all the same.
"""

import subprocess  # nosec B404 - the app is started from its venv
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import anima_merger
from anima_merger.bootstrap.hardware import detect_hardware
from anima_merger.bootstrap.old_data import OldDataError, find_old_data, tool_caches
from anima_merger.bootstrap.old_data_prompt import (
    OPTIONS,
    REMOVE,
    AskFn,
    Console,
    remove_command,
    settle_old_data,
)
from anima_merger.bootstrap.plan import InstallRequest, plan_install
from anima_merger.bootstrap.session import gpu_check_failed_lines, install, prepare
from anima_merger.bootstrap.tools import find_git, find_python
from anima_merger.bootstrap.uninstall import UNINSTALL, uninstall_command
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.jobs import Cancelled
from anima_merger.runtime.cache_env import cache_environment
from anima_merger.runtime.data_dir import (
    APP_DATA_FOLDER,
    APP_HOME_ENV,
    DATA_DIR_ENV,
    check_app_home_writable,
    check_data_dir,
    chosen_data_dir,
    default_data_dir,
    saved_data_dir,
    settings_file,
)
from anima_merger.runtime.data_dir_access import check_data_dir_access
from anima_merger.runtime.paths import RuntimePaths

_OPTIONS = (*OPTIONS, UNINSTALL)
EXIT_FAILED = 1
EXIT_CANCELLED = 130
CANCELLED = "Cancelled. Start the app again to resume the installation."

WriteFn = Callable[[str], None]  # one line, without the line end
RunApp = Callable[[Sequence[str], Mapping[str, str]], int]
Interactive = Callable[[], bool]


def _run_app(command: Sequence[str], environment: Mapping[str, str]) -> int:
    return subprocess.call(list(command), env=dict(environment))  # nosec B603 - venv Python, list


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def app_command(paths: RuntimePaths, arguments: Sequence[str]) -> tuple[str, ...]:
    """The app started from its venv, isolated from the folder the user is in."""
    return (str(paths.venv_python), "-I", "-m", "anima_merger", *arguments)


def _stdout(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _stderr(line: str) -> None:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def launch(  # noqa: PLR0913 - the outside world is passed in, so the tests can replace it
    arguments: Sequence[str],
    app_source: Path,
    environment: Mapping[str, str],
    home: Path,
    *,
    platform: str = sys.platform,
    run_app: RunApp = _run_app,
    out: WriteFn = _stdout,
    err: WriteFn = _stderr,
    ask: AskFn = input,
    interactive: Interactive = _interactive,
) -> int:
    """Install what is missing, start the app with `arguments` and return its exit code."""
    told = {**environment, APP_HOME_ENV: str(app_source)}
    option = arguments[0] if arguments and arguments[0] in _OPTIONS else None
    rest = tuple(arguments[1:] if option else arguments)
    try:
        _check_options(option, rest)
        console = Console(out, err, ask, interactive(), tool_caches(told, home))
        if option == UNINSTALL:
            uninstall_command(app_source, told, home, platform, console)
            return 0
        if option == REMOVE:
            protected = (_data_dir(told, home, platform), app_source)
            old = find_old_data(platform, told, home)
            remove_command(old, app_source / APP_DATA_FOLDER, console, protected)
            return 0
        start = _Start(app_source, told, home, platform)
        paths = _ready_runtime(start, console, option)
        return run_app(app_command(paths, rest), {**told, **cache_environment(paths)})
    except (KeyboardInterrupt, Cancelled):
        err(CANCELLED)
        return EXIT_CANCELLED
    except AnimaMergerError as exc:
        err(f"Error: {exc}")
        return EXIT_FAILED


def _check_options(option: str | None, rest: tuple[str, ...]) -> None:
    """One launcher option, first; nothing after those that start no app."""
    if any(argument in _OPTIONS for argument in rest):
        raise OldDataError(
            f"Give one of {', '.join(_OPTIONS)} at most, as the first argument of the launcher."
        )
    if option in (REMOVE, UNINSTALL) and rest:
        raise OldDataError(f"{option} does not start the app: give it alone.")


@dataclass(frozen=True, slots=True)
class _Start:
    app_source: Path
    environment: Mapping[str, str]
    home: Path
    platform: str


def _data_dir(environment: Mapping[str, str], home: Path, platform: str) -> Path:
    saved = saved_data_dir(settings_file(platform, environment, home))
    default = default_data_dir(platform, environment, home)
    return check_data_dir(chosen_data_dir(environment, saved, default))


def _settle_old_data(start: _Start, console: Console, option: str | None) -> None:
    """Before the settings are read: a copy brings the old ones in."""
    own = start.app_source / APP_DATA_FOLDER
    default = default_data_dir(start.platform, start.environment, start.home)
    if chosen_data_dir(start.environment, None, default) != own:
        if option is not None:
            raise OldDataError(
                f"{option} works only when the app keeps its data in its own folder, and "
                f"another data folder is chosen with {DATA_DIR_ENV}."
            )
        return
    check_app_home_writable(start.app_source)
    old = find_old_data(start.platform, start.environment, start.home)
    protected = (own, start.app_source)
    settle_old_data(old, own, console, option, protected)


def _ready_runtime(start: _Start, console: Console, option: str | None) -> RuntimePaths:
    app_source, platform = start.app_source, start.platform
    out, err = console.out, console.err
    _settle_old_data(start, console, option)
    chosen = _data_dir(start.environment, start.home, platform)
    if chosen == app_source / APP_DATA_FOLDER:
        check_app_home_writable(app_source)
    paths = RuntimePaths(chosen, platform)
    # Before the markers are trusted and the venv is run: the folder may have changed hands
    # or permissions since the runtime was installed.
    for warning in check_data_dir_access(paths):
        err(f"Warning: {warning}")
    request = InstallRequest(find_python(), find_git(), app_source, anima_merger.__version__)
    plan = plan_install(paths, request)
    if not plan.install_steps:
        return paths
    out(f"Installing what the app needs in {str(paths.root)!r} ({len(plan.steps)} steps).")
    for warning in prepare(plan, paths, platform, detect_hardware(paths.root)):
        err(f"Warning: {warning}")
    outcome = install(plan, paths, out)
    if not outcome.gpu_check_passed:
        for line in gpu_check_failed_lines(outcome.log):
            err(line)
    return paths
