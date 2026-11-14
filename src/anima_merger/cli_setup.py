"""The `anima-merger setup` command: install what is missing of the app's runtime.

torch is never loaded here: the command plans with the standard library and runs the steps as
subprocesses, so it also works before anything is installed. The installation itself is in
`bootstrap.session`, shared with the launcher.
"""

import argparse
import os
import sys
from pathlib import Path

import anima_merger
from anima_merger.bootstrap.hardware import detect_hardware, hardware_lines, platform_warnings
from anima_merger.bootstrap.plan import InstallRequest, gpu_check_pending, plan_install
from anima_merger.bootstrap.session import gpu_check_failed_lines, install, prepare
from anima_merger.bootstrap.tools import find_git, find_python
from anima_merger.cli import EXIT_OK, print_lines
from anima_merger.cli_format import safe_text
from anima_merger.cli_run import guarded
from anima_merger.cli_setup_format import (
    CANCELLED,
    COMPLETED,
    NOTHING_TO_INSTALL,
    check_lines,
    place_lines,
)
from anima_merger.runtime.data_dir import (
    DATA_DIR_ENV,
    check_data_dir,
    chosen_data_dir,
    default_data_dir,
    settings_file,
)
from anima_merger.runtime.data_dir_access import check_data_dir_access
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import (
    Settings,
    SettingsError,
    load_settings,
    save_settings,
    with_data_dir,
)

_PLATFORM = sys.platform
_VARIABLE_AND_OPTION = (
    f"--data-dir cannot be used while the variable {DATA_DIR_ENV} is set: the variable would "
    "win, and the folder you gave would be saved but not used. Unset the variable, or leave "
    "out --data-dir"
)


def _app_source() -> Path:
    """The folder with the app's pyproject.toml when the app runs from its own folder."""
    return Path(anima_merger.__file__).resolve().parents[2]


def _settings_for(args: argparse.Namespace, settings_path: Path) -> Settings:
    """The saved settings, with --data-dir applied but not saved yet (see `_setup`)."""
    settings = load_settings(settings_path)
    if args.data_dir is None:
        return settings
    if os.environ.get(DATA_DIR_ENV):
        raise SettingsError(_VARIABLE_AND_OPTION)
    return with_data_dir(settings, Path(os.path.abspath(args.data_dir)))


def _source_of(args: argparse.Namespace, settings: Settings) -> str:
    if os.environ.get(DATA_DIR_ENV):
        return f"from the variable {DATA_DIR_ENV}"
    if args.data_dir is not None:
        return "from --data-dir"
    return "from the settings file" if settings.data_dir is not None else "the default"


def _setup(args: argparse.Namespace) -> int:
    settings_path = settings_file(_PLATFORM, os.environ, Path.home())
    settings = _settings_for(args, settings_path)
    default = default_data_dir(_PLATFORM, os.environ, Path.home())
    data_dir = check_data_dir(chosen_data_dir(os.environ, settings.data_dir, default))
    paths = RuntimePaths(data_dir)
    # Before the markers are read: an existing folder must be the user's own. Nothing is created.
    access_warnings = check_data_dir_access(paths)
    request = InstallRequest(
        find_python(),
        find_git(),
        _app_source(),
        anima_merger.__version__,
        reinstall_app=args.reinstall_app,
    )
    plan = plan_install(paths, request)
    hardware = detect_hardware(data_dir)
    print_lines(place_lines(settings_path, data_dir, _source_of(args, settings)))
    if args.check:
        print_lines(hardware_lines(hardware))
        print_lines(check_lines(plan, gpu_check_passed=not gpu_check_pending(paths)))
        print_lines((*platform_warnings(_PLATFORM), *access_warnings), stderr=True)
        return EXIT_OK
    if plan.steps:
        print_lines(prepare(plan, paths, _PLATFORM, hardware), stderr=True)
    else:
        print_lines(access_warnings, stderr=True)
    if args.data_dir is not None:  # the folder passed every check: only now it is remembered
        save_settings(settings_path, settings)
    if not plan.steps:
        print_lines([NOTHING_TO_INSTALL])
        return EXIT_OK
    outcome = install(plan, paths, lambda line: print_lines([line]))
    if not outcome.gpu_check_passed:
        print_lines(gpu_check_failed_lines(outcome.log), stderr=True)
        return EXIT_OK
    print_lines([COMPLETED, f"Log: {safe_text(str(outcome.log))}"])
    return EXIT_OK


def run_setup(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _setup(args), cancelled=CANCELLED)
