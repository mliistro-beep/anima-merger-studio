"""Record a run of an operation command in the History, whatever way it ends.

`cli._main` runs the operation commands through `run_recorded` (not `--check` runs, which write
nothing, and not the commands that only show or set things up). The command runs inside
`core.run_notes.collecting()`, which learns the files it wrote and the errors it printed; then
one entry is appended to `history.jsonl` in the data folder. The window runs its jobs through
this same command line, so they are recorded too.

Recording never changes the result of the operation: if the entry cannot be written, a warning
says why and the exit code (or the error) stays the one of the command. Only the History file is
read and written here; finding it makes nothing, recording makes the data folder (private) when
missing.
"""

import argparse
import contextlib
import os
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from anima_merger import __version__
from anima_merger.cli import EXIT_OK, EXIT_PIPE_CLOSED, print_lines
from anima_merger.cli_run import failure_text
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.run_notes import RunNotes, collecting
from anima_merger.history.journal import HistoryCompactionError, append_entry
from anima_merger.history.location import journal_path_for
from anima_merger.history.model import EXIT_CANCELLED, new_entry_id
from anima_merger.history.record import RunFacts, build_entry, recipe_hashes, source_candidates
from anima_merger.runtime.data_dir import DATA_DIR_ENV, settings_file
from anima_merger.runtime.settings import Settings, load_settings

_EXIT_UNEXPECTED: Final = 1
_PRIVATE_MODE: Final = 0o700
NOT_RECORDED = (
    "warning: this run was not recorded in the History ({reason}). The operation itself is not "
    "affected; fix the problem for the next runs"
)
NOT_SHORTENED = "warning: this run was recorded in the History, but {reason}"
PIPE_CLOSED = "the output pipe was closed"
CWD_GONE = "the working folder of the run is gone"

type Runner = Callable[[argparse.Namespace], int]


def current_settings() -> Settings:
    """The settings the data folder is chosen with: the defaults when the variable names the
    data folder (it wins, so a damaged settings file does not matter then), else the file."""
    if os.environ.get(DATA_DIR_ENV):
        return Settings()
    return load_settings(settings_file(sys.platform, os.environ, Path.home()))


def journal_path() -> Path:
    """The journal in the data folder the app uses now (the variable, the settings, or the
    default); nothing is made. AnimaMergerError when it cannot be used."""
    return journal_path_for(current_settings(), sys.platform, os.environ, Path.home())


def made_journal_path() -> Path:
    """`journal_path`, its data folder made (private) when missing."""
    path = journal_path()
    try:
        path.parent.mkdir(mode=_PRIVATE_MODE, parents=True, exist_ok=True)
    except OSError as exc:
        raise AnimaMergerError(failure_text(exc)) from exc
    return path


def command_tokens(argv: Sequence[str], command: str) -> tuple[str, ...]:
    """The command line from the name of the command on. The global options before it (such as
    `--events`) take no value and are not part of the operation; a command line that does not
    have that shape is kept whole, so no argument is lost."""
    tokens = tuple(argv)
    if not tokens:
        return (command,)
    first = next((i for i, token in enumerate(tokens) if not token.startswith("-")), None)
    if first is not None and tokens[first] == command:
        return tokens[first:]
    return tokens


def _start_cwd() -> Path | None:
    """The working folder when the run starts, or None when it is gone already."""
    try:
        return Path(os.getcwd())
    except OSError:
        return None


def _facts(
    args: argparse.Namespace,
    tokens: tuple[str, ...],
    cwd: Path,
    started: datetime,
    seconds: float,
    code: int,
    notes: RunNotes,
    extra_error: str | None,
) -> RunFacts:
    errors = notes.errors if extra_error is None else (*notes.errors, extra_error)
    return RunFacts(
        command=args.command,
        args=tokens,
        cwd=cwd,
        started=started,
        duration_s=seconds,
        exit_code=code,
        written=notes.written,
        written_dropped=notes.written_dropped,
        errors=errors,
        candidates=source_candidates(vars(args).values(), cwd),
        app_version=__version__,
    )


def _warn(text: str, reason: str) -> None:
    # With the output pipe gone nobody is left to read the warning: it must not replace the
    # error that ends the run.
    with contextlib.suppress(OSError):
        print_lines([text.format(reason=reason)], stderr=True)


def _append(facts: RunFacts) -> None:
    entry = build_entry(facts, entry_id=new_entry_id(), hashes=recipe_hashes(facts.written))
    append_entry(made_journal_path(), entry)


def _record(make_facts: Callable[[], RunFacts | None]) -> None:
    """Append the entry of the facts `make_facts` gives; a warning instead of an error when it
    cannot be done. Nothing escapes from here: an error while recording must neither change the
    exit code of the operation nor hide the error that ended it."""
    try:
        facts = make_facts()
        if facts is None:
            _warn(NOT_RECORDED, CWD_GONE)
            return
        _append(facts)
    except HistoryCompactionError as exc:
        _warn(NOT_SHORTENED, str(exc))
    except ValidationError as exc:
        _warn(NOT_RECORDED, f"{exc.error_count()} value(s) cannot be stored")
    except (AnimaMergerError, OSError) as exc:
        _warn(NOT_RECORDED, failure_text(exc))
    except Exception as exc:  # reported as a warning, see the docstring
        _warn(NOT_RECORDED, type(exc).__name__)


def _exit_code(exc: SystemExit) -> int:
    """The exit code of `sys.exit(...)`: None is success, a message is a failure."""
    if exc.code is None:
        return EXIT_OK
    return exc.code if isinstance(exc.code, int) else _EXIT_UNEXPECTED


def run_recorded(args: argparse.Namespace, argv: Sequence[str], runner: Runner) -> int:
    """Run `runner(args)` and record the run in the History; return its exit code. An exception
    that escapes the command is recorded too, then goes on."""
    tokens = command_tokens(argv, args.command)
    cwd = _start_cwd()
    started = datetime.now(UTC)
    clock = time.monotonic()
    code = _EXIT_UNEXPECTED
    extra_error: str | None = None
    with collecting() as notes:
        try:
            code = runner(args)
        except KeyboardInterrupt:
            code = EXIT_CANCELLED
            raise
        except BrokenPipeError:
            code, extra_error = EXIT_PIPE_CLOSED, PIPE_CLOSED
            raise
        except SystemExit as exc:
            code = _exit_code(exc)
            raise
        except BaseException as exc:
            extra_error = f"unexpected error: {type(exc).__name__}"
            raise
        finally:
            seconds = time.monotonic() - clock

            def make_facts() -> RunFacts | None:
                if cwd is None:
                    return None
                return _facts(args, tokens, cwd, started, seconds, code, notes, extra_error)

            _record(make_facts)
    return code
