"""A job to run: a label for the user and the arguments of one `anima-merger` command.

The arguments are a list, never a shell string, so a file name with spaces or quotes is one
argument and nothing is interpreted. `equivalent_command` is the same command as a line to show
(controls and bidi characters made visible), for display only: it is never run;
`copyable_command` is the same line only when it is safe to paste into a terminal.

The first argument must be the name of a command of the app. For the rest, callers build the
arguments with `job_args`: a path the user chose is made absolute (so it cannot be read as an
option and does not depend on the folder the app runs in), a value that could start with `-` is
given as `--option=value`, and the positionals come after `--`. The parsers of the app take
`--` (argparse) and no abbreviated options (`allow_abbrev=False`).
"""

import os
import shlex
import subprocess  # nosec B404 - only list2cmdline, to quote a line for display
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.child_output import clean_line
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import is_plain

_POSIX = os.name == "posix"
_PROGRAM = "anima-merger"
# The commands of the app (the sub-parsers of `cli.build_parsers`; a test keeps this in sync, so
# that this module does not import the whole command line).
KNOWN_COMMANDS = (
    "analyze",
    "bake",
    "blockmap",
    "blocks",
    "compare",
    "compat",
    "compat-fix",
    "convert",
    "explore",
    "extract",
    "generate",
    "grid",
    "history",
    "inspect",
    "library",
    "lora-merge",
    "lora-resize",
    "merge",
    "models",
    "recipe",
    "remap",
    "setup",
)


class InvalidJobSpec(AnimaMergerError):
    """The label or the arguments of a job cannot be used."""


@dataclass(frozen=True)
class JobSpec:
    label: str
    args: tuple[str, ...]
    # The folder the command runs in; None: the folder of the app. A command line recorded from
    # a terminal may hold paths relative to the folder it was typed in.
    cwd: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise InvalidJobSpec("A job needs a label to show to the user")
        given: object = self.args
        if isinstance(given, str):
            raise InvalidJobSpec("The arguments of a job are a list, not a shell string")
        args = tuple(self.args)
        if not args:
            raise InvalidJobSpec("A job needs at least the name of the command to run")
        if not all(isinstance(arg, str) and "\x00" not in arg for arg in args):
            raise InvalidJobSpec("The arguments of a job must be text without NUL characters")
        if args[0] not in KNOWN_COMMANDS:
            shown = clean_line(args[0])
            raise InvalidJobSpec(
                f"A job must start with the name of a command of the app, not {shown!r}"
            )
        if self.cwd is not None and not (isinstance(self.cwd, Path) and self.cwd.is_absolute()):
            raise InvalidJobSpec("The folder a job runs in must be an absolute path")
        object.__setattr__(self, "args", args)  # the copy is frozen too
        object.__setattr__(self, "label", clean_line(self.label))  # it is shown as it is

    @property
    def command(self) -> list[str]:
        return job_command(self.args)


def job_command(args: tuple[str, ...]) -> list[str]:
    """The command that runs `args` in a child: the Python that runs the app, isolated (no
    PYTHON* variables, no user site, no current folder on the path), in UTF-8 mode whatever the
    locale (`-I` ignores PYTHONUTF8), with `--events`."""
    return [sys.executable, "-I", "-X", "utf8", "-m", "anima_merger", "--events", *args]


type JobOption = str | tuple[str, str]  # `--flag`, or (`--name`, value) given as `--name=value`


type PathList = tuple[str, Sequence[Path]]  # an option that takes several files (`--merge A B`)


def job_args(
    command: str,
    *,
    options: Sequence[JobOption] = (),
    positionals: Sequence[str | Path] = (),
    path_lists: Sequence[PathList] = (),
) -> tuple[str, ...]:
    """The arguments of a job built the safe way: `command`, the options (a value goes in the
    same argument as its name, `--name=value`, so a value that starts with `-` is no option),
    the options that take several files (the name, then each file made absolute, which starts
    with `/` and so is never read as an option), then `--` and the positionals; a `Path` is made
    absolute, a `str` is passed as it is."""
    given = [_option(option) for option in options]
    lists = [arg for path_list in path_lists for arg in _path_list(path_list)]
    tail = [os.path.abspath(p) if isinstance(p, Path) else p for p in positionals]
    return (command, *given, *lists, *(("--", *tail) if tail else ()))


def _path_list(path_list: PathList) -> list[str]:
    name, paths = path_list
    if not isinstance(name, str) or not name.startswith("--") or "=" in name or len(name) < 3:
        raise InvalidJobSpec("An option of a job must be a long option name such as '--merge'")
    if not paths or not all(isinstance(path, Path) for path in paths):
        raise InvalidJobSpec(f"The option {name} needs one or more files")
    return [name, *(os.path.abspath(path) for path in paths)]


def _option(option: JobOption) -> str:
    if isinstance(option, str):
        name, value = option, None
    else:
        name, value = option
    if not isinstance(name, str) or not name.startswith("--") or "=" in name or len(name) < 3:
        raise InvalidJobSpec("An option of a job must be a long option name such as '--out'")
    if value is None:
        return name
    if not isinstance(value, str):
        raise InvalidJobSpec(f"The value of the option {name} must be text")
    return f"{name}={value}"


def equivalent_command(args: tuple[str, ...]) -> str:
    """The line to show for the same command, quoted for the shell of the system, with controls
    and bidi characters shown as `<U+XXXX>`. For display only: see `copyable_command`."""
    shown = tuple(clean_line(arg) for arg in args)
    quoted = shlex.join(shown) if _POSIX else subprocess.list2cmdline(list(shown))
    return f"{_PROGRAM} {quoted}"


def copyable_command(args: tuple[str, ...]) -> str | None:
    """The line to paste into a terminal, or None when that is not safe: an argument holds a
    control, invisible or separator character (it could run another command or hide what it
    does), or the system has no POSIX shell to quote for."""
    if not _POSIX or not all(is_plain(arg) for arg in args):
        return None
    return f"{_PROGRAM} {shlex.join(args)}"
