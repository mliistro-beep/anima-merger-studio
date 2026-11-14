"""Finds what the installation needs on this system: a Python able to create the venv, and git.

Standard library only. The candidates come from PATH, as for any command the user types: the
short question each is asked (an argument list, isolated mode, a timeout, a cleaned environment)
says that it is new enough and can create a venv, not that it is trustworthy. The path that is
returned is absolute, so the program that was asked is the one that runs later, whatever the
folder the steps run in.
"""

import os
import shutil
import subprocess  # nosec B404 - a candidate Python is asked for its version
from collections.abc import Callable, Mapping
from typing import Any

from anima_merger.bootstrap.plan import MIN_PYTHON, PYTHON_CANDIDATES
from anima_merger.bootstrap.runner import clean_environment

PROBE_TIMEOUT_S = 15
# ensurepip is what `python -m venv` needs to put pip in the venv; Debian ships it apart.
VERSION_PROBE = "import sys, venv, ensurepip; print('%d.%d' % sys.version_info[:2])"

Which = Callable[[str], str | None]
Runner = Callable[..., "subprocess.CompletedProcess[Any]"]


def which_absolute(name: str) -> str | None:
    """`shutil.which` over the absolute folders of PATH only: an empty or relative entry means
    "the folder I am in", and a program found there is whatever that folder happens to hold."""
    folders = [
        entry for entry in os.environ.get("PATH", "").split(os.pathsep) if os.path.isabs(entry)
    ]
    return shutil.which(name, path=os.pathsep.join(folders))


def find_python(
    which: Which = which_absolute,
    run: Runner = subprocess.run,
    resolve: Callable[[str], str] = os.path.realpath,
    environment: Mapping[str, str] | None = None,
) -> str | None:
    """The path of the first usable candidate, or None.

    Usable means on PATH, new enough and able to create a venv with pip. Names that lead to an
    interpreter already asked (python3 -> python3.14) are skipped.
    """
    cleaned = clean_environment(os.environ if environment is None else environment)
    asked: set[str] = set()
    for name in PYTHON_CANDIDATES:
        found = which(name)
        if found is None:
            continue
        path = os.path.abspath(found)  # PATH may hold relative entries
        real = resolve(path)
        if real in asked:
            continue
        asked = asked | {real}
        version = _probe_version(path, run, cleaned)
        if version is not None and version >= MIN_PYTHON:
            return path
    return None


def find_git(which: Which = which_absolute) -> str | None:
    """The absolute path of git, or None."""
    found = which("git")
    return None if found is None else os.path.abspath(found)


def _probe_version(
    path: str, run: Runner, environment: Mapping[str, str]
) -> tuple[int, int] | None:
    try:
        result = run(
            [path, "-I", "-c", VERSION_PROBE],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=PROBE_TIMEOUT_S,
            env=dict(environment),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    major, _, minor = result.stdout.strip().partition(".")
    if not (major.isdigit() and minor.isdigit()):
        return None
    return int(major), int(minor)
