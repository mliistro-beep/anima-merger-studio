"""The `anima-merger` command line. For now only `inspect`; the GUI comes with M1.

    anima-merger inspect PATH [PATH ...] [--csv FILE] [--overwrite] [--no-recursive]
                         [--summary-only]

Exit codes:
    0    the inspection completed (files that are not Anima, or are rejected, are results)
    1    an input path or the CSV destination is not valid, or the CSV could not be written
    2    wrong command line (a usage error)
    130  cancelled with Ctrl+C (no half-written CSV is left behind)
    141  the program reading the output closed it early (`anima-merger inspect X | head`);
         128 + SIGPIPE, the usual shell code for a closed pipe

This module only parses the command line and prints; the text is built by `cli_format` and
the work is done by `core.inspect`.
"""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from anima_merger import __version__
from anima_merger.cli_format import format_summary, report_lines, safe_text
from anima_merger.core.inspect import (
    CsvExportError,
    InspectPathError,
    InspectResult,
    check_csv_destination,
    inspect_paths,
    write_csv,
)
from anima_merger.core.jobs import ProgressFn

EXIT_OK = 0
EXIT_BAD_INPUT = 1
EXIT_USAGE = 2
EXIT_CANCELLED = 130
EXIT_PIPE_CLOSED = 141  # 128 + SIGPIPE

PROG = "anima-merger"
_CLEAR_LINE = "\r\x1b[K"

_EXIT_CODES_HELP = """\
exit codes:
  0    the inspection completed (files that are not Anima, or that are rejected, are
       results, not errors: read their lines)
  1    a path you gave, or the CSV destination, is not valid, or the CSV could not be written
  2    wrong command line
  130  cancelled with Ctrl+C; no half-written CSV is left behind
  141  the program reading the output (for example 'head') closed it early; not an error of
       the inspection, the rest of the output was simply not wanted
"""

_INSPECT_DESCRIPTION = """\
Look at .safetensors model files and say what each one is: an Anima checkpoint, a LoRA, the
text encoder, a model of another family, or a file the app cannot use yet, and why. Only the
headers are read, so it is fast and uses almost no memory. Nothing is changed or written
except the CSV you ask for.

Each file gets one line: group, size (powers of 1000: KB, MB, GB), a short detail, and the
path. Files with a problem get an explanation on the next line; LoRAs whose metadata alpha
differs from the alpha actually applied get a warning line. A summary closes the output.
"""


def _build_parsers() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Anima Merger Studio on the command line.",
        epilog="Run 'anima-merger inspect --help' for the details of the inspect command.",
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    inspect_parser = commands.add_parser(
        "inspect",
        help="say what each model file is, from its header",
        description=_INSPECT_DESCRIPTION,
        epilog=_EXIT_CODES_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    inspect_parser.add_argument(
        "paths",
        nargs="+",
        metavar="PATH",
        help="a .safetensors file or a folder; folders are searched for .safetensors files",
    )
    inspect_parser.add_argument(
        "--csv",
        type=Path,
        metavar="FILE",
        help="also save one row per file in a CSV table you can open in a spreadsheet; "
        "the file is written only when the whole inspection is finished",
    )
    inspect_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the --csv file if it already exists (without this, an existing file is "
        "refused and left untouched); only valid together with --csv",
    )
    inspect_parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="look only in the folders you give, not in the folders inside them",
    )
    inspect_parser.add_argument(
        "--summary-only",
        action="store_true",
        help="print only the summary (counts by group and kind), not a line per file; "
        "problems of single files are then visible only in the CSV",
    )
    return parser, inspect_parser


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser, inspect_parser = _build_parsers()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        raise SystemExit(EXIT_USAGE)
    if args.overwrite and args.csv is None:
        inspect_parser.error("--overwrite only makes sense together with --csv FILE")
    return args


def _progress_for(stream: TextIO) -> ProgressFn | None:
    """A callback that shows `done/total` in place, or None when `stream` is not a terminal."""
    if not stream.isatty():
        return None

    def show(done: int, total: int) -> None:
        stream.write(f"\r{done}/{total}")
        stream.flush()

    return show


def _clear_progress(stream: TextIO) -> None:
    if stream.isatty():
        stream.write(_CLEAR_LINE)
        stream.flush()


def _error(text: str) -> None:
    print(f"{PROG}: error: {safe_text(text)}", file=sys.stderr)


def _print_result(result: InspectResult, csv_path: Path | None, *, summary_only: bool) -> None:
    if not summary_only:
        lines = report_lines(result.reports)
        if lines:
            print("\n".join(lines), end="\n\n")
    print("\n".join(format_summary(result, csv_path)))


def _cancel_text(wants_csv: bool, csv_path: Path | None) -> str:
    if csv_path is not None:
        return f"Inspection cancelled; the CSV was already written: {safe_text(str(csv_path))}"
    return "Inspection cancelled; no CSV was written." if wants_csv else "Inspection cancelled."


def _inspect(args: argparse.Namespace) -> int:
    csv_path = None
    try:
        if args.csv is not None:  # fail before the scan, not after minutes of work
            check_csv_destination(args.csv, overwrite=args.overwrite)
        try:
            result = inspect_paths(
                args.paths, recursive=not args.no_recursive, progress=_progress_for(sys.stderr)
            )
        finally:
            _clear_progress(sys.stderr)
        if args.csv is not None:
            csv_path = write_csv(result, args.csv, overwrite=args.overwrite)
        _print_result(result, csv_path, summary_only=args.summary_only)
        sys.stdout.flush()  # a closed pipe is found here, not at interpreter exit
    except KeyboardInterrupt:
        print(_cancel_text(args.csv is not None, csv_path), file=sys.stderr)
        return EXIT_CANCELLED
    except (InspectPathError, CsvExportError) as exc:
        _error(str(exc))
        return EXIT_BAD_INPUT
    return EXIT_OK


def _discard_stdout() -> None:
    """Point stdout at the null device so nothing more is written to the closed pipe, not even
    when the interpreter flushes at exit (the recipe of the Python documentation)."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, sys.stdout.fileno())
    finally:
        os.close(devnull)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    try:
        args = _parse(argv)
    except SystemExit as exit_request:  # help, version and usage errors end the parse
        return exit_request.code if isinstance(exit_request.code, int) else EXIT_USAGE
    try:
        return _inspect(args)
    except BrokenPipeError:
        _discard_stdout()
        return EXIT_PIPE_CLOSED
