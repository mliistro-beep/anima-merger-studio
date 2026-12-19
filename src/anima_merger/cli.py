"""The `anima-merger` command line: `inspect`, `blockmap`, `merge`, `bake`, `lora-merge`,
`lora-resize`, `extract`, `convert`, `remap`, `recipe`, `compat`, `compat-fix`, `analyze`,
`compare`, `setup`, `models`, `library`, `history`, `generate`, `grid`, `blocks`, `explore`, and
`gui` (the window; also what `anima-merger` does alone when a display is available).

    anima-merger gui
    anima-merger inspect PATH [PATH ...] [--csv FILE] [--overwrite] [--no-recursive]
                         [--summary-only]
    anima-merger blockmap PATH [PATH ...] [--labels FILE] [--out DIR] [--hash] [--no-recursive]
    anima-merger merge MODEL MODEL [MODEL ...] --out FILE [--method NAME]
                       [--weights TEXT | --preset NAME | --random-seed N] [--low X] [--high X]
                       [--precision P] [--keep-prefix] [--new-blocks MODE] [--no-hash] [--check]
    anima-merger bake CHECKPOINT --out FILE --lora FILE [--strength S] [--weights TEXT]
                      [--source-blocks N] [--lora FILE ...] [--precision P] [--keep-prefix]
                      [--no-hash] [--te-dir DIR] [--check]
    anima-merger lora-merge --out FILE --lora FILE [--strength S] [--weights TEXT]
                            [--source-blocks N] [--lora FILE ...] [--mode concat|svd] [--rank N]
                            [--rank-method fixed|sv_ratio|sv_cumulative|sv_fro|sv_knee]
                            [--rank-param X] [--no-te] [--metadata merged|minimal|first|all]
                            [--format kohya|peft]
                            [--precision keep|fp32|bf16|fp16] [--no-hash] [--check]
    anima-merger lora-resize LORA --out FILE [--rank N]
                             [--rank-method fixed|sv_ratio|sv_cumulative|sv_fro|sv_knee]
                             [--rank-param X] [--source-blocks N] [--no-te]
                             [--metadata first|merged|minimal|all] [--format kohya|peft]
                             [--precision keep|fp32|bf16|fp16] [--no-hash] [--check] [--csv FILE]
    anima-merger extract --base FILE --tuned FILE --out FILE [--rank N]
                         [--rank-method fixed|sv_ratio|sv_fro] [--rank-param X]
                         [--include adaln,llm_adapter] [--format kohya|peft]
                         [--precision keep|fp32|bf16|fp16] [--no-hash] [--check] [--csv FILE]
    anima-merger convert FILE --out FILE (--precision P | --format F | --prefix PREFIX)
    anima-merger remap LORA --out FILE --blocks N [--source-blocks N]
    anima-merger recipe FILE
    anima-merger compat --lora FILE [--strength S] [--weights TEXT] [--source-blocks N]
                        --lora FILE [...] [--base CKPT] [--all-pairs] [--json FILE] [--csv FILE]
    anima-merger compat --epochs PATH [PATH ...] [--strength S] [--weights TEXT]
                        [--source-blocks N] [--base CKPT] [--json FILE] [--csv FILE]
    anima-merger compat-fix --keep FILE --fix FILE --out FILE [--side output|input] [--amount X]
                            [--directions all|N] [--blocks LIST]
                            [--metadata first|merged|minimal|all]
                            [--precision keep|fp32|bf16|fp16] [--no-hash] [--keep-source-blocks N]
                            [--fix-source-blocks N] [--check] [--json FILE]
    anima-merger analyze FILE [--header-only] [--source-blocks N] [--json FILE] [--csv FILE]
    anima-merger compare A B [--json FILE] [--csv FILE]
    anima-merger setup [--check] [--reinstall-app] [--data-dir DIR]
    anima-merger models [link NAME FILE | unlink NAME | verify | download NAME]
    anima-merger library [folders [add DIR | remove DIR] | scan | list [filters] | show FILE |
                          set FILE [changes] | forget [PLACE] | import-labels CSV]
    anima-merger history [list [--limit N] [--outcome O] [--command C] [--search TEXT] |
                          search TEXT | show ID]
    anima-merger generate --model CKPT --prompt TEXT [--negative TEXT] [--out FILE.png]
                          [--lora FILE [--strength S] ...] [--width PX] [--height PX]
                          [--steps N] [--cfg X] [--seed N] [--sampler er_sde|euler]
                          [--flow-shift X] [--no-hash] [--check]
    anima-merger grid --model CKPT --prompt TEXT --x NAME=V1,V2,... [--y ...] [--z ...]
                      [--out DIR] [the other options of generate]
    anima-merger grid --queue FILE [FILE ...] [--check] [--no-hash]
    anima-merger blocks --model CKPT --prompt TEXT --lora FILE [--strength S] [--value V]
                        [--groups N | --blocks LIST] [--out DIR] [the other options of generate]
    anima-merger explore --merge A B [C ...] --prompt TEXT [--method M] [--count N] [--low X]
                         [--high X] [--explore-seed S] [--out DIR] [the other options of generate]

Exit codes (the same for every command; the meaning of 0 and 1 is in each command's `--help`):
    0    the run completed (files that are not usable are results, not errors)
    1    an input path or a destination is not valid, an operation was refused, or an output
         could not be written
    2    wrong command line (a usage error)
    130  cancelled with Ctrl+C (no half-written output file is left behind)
    141  the program reading the output closed it early (`anima-merger inspect X | head`);
         128 + SIGPIPE, the usual shell code for a closed pipe

This module parses the command line (the parsers of `merge`, `convert`, `remap` and `recipe` are
in `cli_parsers`, their help in `cli_help`) and runs `inspect`; its text is built by `cli_format`
and the work is done by `core.inspect`. The other commands live in `cli_blockmap`, `cli_merge`,
`cli_convert`, `cli_remap` and `cli_recipe`, each with its text builder, and are imported only when
the command runs (`_LAZY_COMMANDS`): most need torch, which takes seconds to load, and `inspect`,
`recipe` and `--help` must stay instant. Printing goes through `print_lines` and `print_error`.
"""

import argparse
import os
import sys
from collections.abc import Callable, Iterable, Sequence
from importlib import import_module
from pathlib import Path
from typing import TextIO, cast

from anima_merger import __version__
from anima_merger.cli_events import Unit, active_sink, run_with_events, wants_events
from anima_merger.cli_events import error as send_error
from anima_merger.cli_format import format_summary, report_lines, safe_text
from anima_merger.cli_history_help import RECORDED_COMMANDS
from anima_merger.cli_parsers import (
    SafeArgumentParser,
    add_operation_parsers,
    check_operation_args,
)
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.inspect import (
    InspectResult,
    check_csv_destination,
    inspect_paths,
    write_csv,
)
from anima_merger.core.jobs import ProgressFn
from anima_merger.core.run_notes import note_error
from anima_merger.display import display_available

EXIT_OK = 0
EXIT_BAD_INPUT = 1
EXIT_USAGE = 2
EXIT_CANCELLED = 130
EXIT_PIPE_CLOSED = 141  # 128 + SIGPIPE

PROG = "anima-merger"
# command -> (module, function): imported only when the command runs, so that `--help` and
# `inspect` never load torch (and `recipe`, which does not need it, never loads pydantic first)
_LAZY_COMMANDS = {
    "gui": ("anima_merger.main", "run_gui"),  # the window: imports Qt only when it runs
    "blockmap": ("anima_merger.cli_blockmap", "run_blockmap"),
    "merge": ("anima_merger.cli_merge", "run_merge"),
    "bake": ("anima_merger.cli_bake", "run_bake"),
    "lora-merge": ("anima_merger.cli_lora_merge", "run_lora_merge"),
    "lora-resize": ("anima_merger.cli_lora_resize", "run_lora_resize"),
    "extract": ("anima_merger.cli_extract", "run_extract"),
    "convert": ("anima_merger.cli_convert", "run_convert"),
    "remap": ("anima_merger.cli_remap", "run_remap"),
    "recipe": ("anima_merger.cli_recipe", "run_recipe"),
    "compat": ("anima_merger.cli_compat", "run_compat"),
    "compat-fix": ("anima_merger.cli_compat_fix", "run_compat_fix_command"),
    "analyze": ("anima_merger.cli_analyze", "run_analyze"),
    "compare": ("anima_merger.cli_compare", "run_compare"),
    "setup": ("anima_merger.cli_setup", "run_setup"),
    "license": ("anima_merger.cli_license", "run_license"),
    "models": ("anima_merger.cli_models", "run_models"),
    "library": ("anima_merger.cli_library", "run_library"),
    "history": ("anima_merger.cli_history", "run_history"),
    "generate": ("anima_merger.cli_generate", "run_generate"),
    "grid": ("anima_merger.cli_grid", "run_grid"),
    "blocks": ("anima_merger.cli_blocks", "run_blocks"),
    "explore": ("anima_merger.cli_explore", "run_explore"),
}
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

_BLOCKMAP_EXIT_CODES_HELP = """\
exit codes:
  0    the run completed. Files that could not be mapped are results, not errors: they are
       listed in the summary and in skipped.csv. Also 0 when no LoRA could be mapped at all
  1    a path you gave, the labels file or the --out folder is not valid (for example an
       output file already exists there), a file could not be hashed or an output could not be
       written. If a write fails midway the message lists the files already written; they stay
       on disk and the set is incomplete because info.json, written last, is missing
  2    wrong command line (for example --hash without --out)
  130  cancelled with Ctrl+C; the message says which output files were already written
  141  the program reading the output (for example 'head') closed it early; not an error of
       the run, the rest of the output was simply not wanted
"""

_BLOCKMAP_DESCRIPTION = """\
Show where each LoRA changes the Anima model. Only LoRA of the 28-block generation are mapped
for now: shares over different block counts cannot be compared directly, so LoRA of at least
40 or 52 blocks are skipped with a reason ('inspect' does recognize them). Every other LoRA is
read and its
update to the transformer is split into shares by block (0 to 27) and by part (self
attention, cross attention, mlp, adaLN); the shares of a LoRA add up to 100%. LoRA are then
grouped by type (from the --labels file), by format and by rank. The rank of a LoRA, for the
rank groups, is the largest rank of its transformer modules (the text encoder part does not
count); files.csv has it in dit_rank_max, next to rank_min and rank_max, which cover the whole
file. The unit of a group is the training folder, not the file: the epochs saved in one folder
count as one run.

The terminal shows, for each group, the median share of each part and the (up to) three blocks
with the most change; blocks whose median share is 0 are not listed, so the cell can show fewer
blocks or none. With --labels a line says how many LoRA got a label, how many did not and which
rows of the labels file matched no LoRA; that is information, not an error (the labels file may
list folders you did not scan), but if no LoRA got a label, check the paths in it. The summary is
printed first, then the tables are written.

With --out four files are written there: files.csv (one row per LoRA), groups.csv (the
statistics of every group), skipped.csv (the files that could not be mapped, with the reason)
and info.json (how the run was made, with the counts of labeled and unlabeled LoRA, written
last). A file name that is not valid UTF-8 is written with \\xNN escapes for its bad bytes, and a
note of the labels file that starts with = + - or @ gets a leading ' in files.csv, so a
spreadsheet does not read it as a formula. Files are never overwritten: if one already exists,
choose another folder. Your LoRA files are only read. A LoRA whose rank is above 4096 is
refused as damaged or not a normal LoRA (real ones are far below), and a LoRA that needs more
memory than the computer has is skipped as damaged while the run continues.

Caution (probable): a LoRA made for a larger generation (Anima-2.9B or 3.8B) that only touches
the first 28 blocks cannot be told apart from a 28-block one, and its shares would land on the
wrong block numbers. If you know a LoRA was trained on Anima-2.9B or 3.8B, leave it out.

Reliability: probable. The numbers say where the LoRA changes the model, not what you will
see in the image. Groups with few units are only indicative. Reading all the tensors takes
time (a minute or more for hundreds of LoRA); progress is shown on a terminal.
"""

_INSPECT_DESCRIPTION = """\
Look at .safetensors model files and say what each one is: an Anima checkpoint, a LoRA, the
text encoder, a model of another family, or a file the app cannot use, and why. Checkpoints of
28, 40 and 52 blocks (Anima 2B, 2.9B and 3.8B) are usable. The Semantic Connector variant of
Anima-3.8B v1.1 gets a warning: it also needs the separate Qwen3.5 4B text encoder and dedicated
ComfyUI/Forge nodes, and the app keeps the connector as it is. Only the
headers are read, so it is fast and uses almost no memory. Nothing is changed or written
except the CSV you ask for.

Each file gets one line: group, size (powers of 1000: KB, MB, GB), a short detail, and the
path. Files with a problem get an explanation on the next line; LoRAs whose metadata alpha
differs from the alpha actually applied get a warning line. A LoRA above 28
blocks is shown as 'at least 40 blocks' (or 52): the size is a lower bound taken from its highest
block (blocks 0-27: 28 blocks, 28-39: 40, 40-51: 52), not a fact about what it was trained for. A
LoRA made for more blocks that only touches the first 28 looks like a 28-block one, because the
file does not say otherwise (reliability: probable). A LoRA with a rank above 4096 is
rejected as damaged or not a normal LoRA (real ones are far below). A name the terminal cannot
show is printed with \\uXXXX escapes. A summary closes the output.
"""


def _add_blockmap_parser(
    commands: "argparse._SubParsersAction[SafeArgumentParser]",
) -> argparse.ArgumentParser:
    parser = commands.add_parser(
        "blockmap",
        help="show where each LoRA changes the model, by block and part",
        description=_BLOCKMAP_DESCRIPTION,
        epilog=_BLOCKMAP_EXIT_CODES_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "paths",
        nargs="+",
        metavar="PATH",
        help="a .safetensors file or a folder; folders are searched for .safetensors files",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        metavar="FILE",
        help="a CSV file (path,type,note) saying which type of LoRA lives in which training "
        "folder; without it every LoRA is 'unlabeled' and only the format and rank groups "
        "are informative. The summary then says how many LoRA got a label and which rows "
        "matched none (information only)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help="an existing folder where files.csv, groups.csv, skipped.csv and info.json are "
        "written; nothing is overwritten, so none of them may exist there yet",
    )
    parser.add_argument(
        "--hash",
        action="store_true",
        help="add the SHA-256 of every LoRA to files.csv, to identify exactly which files were "
        "used (slower: every file is read once more); needs --out",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="look only in the folders you give, not in the folders inside them",
    )
    return parser


_Parsers = tuple[
    argparse.ArgumentParser,
    argparse.ArgumentParser,
    argparse.ArgumentParser,
    dict[str, argparse.ArgumentParser],
]


def _build_parsers() -> _Parsers:
    return build_parsers()


def command_parsers() -> dict[str, argparse.ArgumentParser]:
    """The parser of every command by name (`inspect`, `merge`, ...), for the guide."""
    for action in build_parsers()[0]._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    raise RuntimeError("the root parser has no commands")


def build_parsers() -> _Parsers:
    """The root parser, then those of `inspect`, `blockmap` and the other commands by name."""
    parser = SafeArgumentParser(
        prog=PROG,
        description="Anima Merger Studio on the command line.",
        epilog="Commands: inspect, blockmap, merge, bake, lora-merge, lora-resize, extract, "
        "convert, remap, recipe, compat, compat-fix, analyze, compare, setup, models, library, "
        "history, generate, grid, blocks, explore, gui. "
        "Run 'anima-merger COMMAND --help' for the details of a command.",
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    parser.add_argument(
        "--events",
        action="store_true",
        help="report as one JSON object per line on stdout (for programs that run this command, "
        "such as the app); must come before the command",
    )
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
    blockmap_parser = _add_blockmap_parser(commands)
    commands.add_parser(
        "gui",
        help="open the window of the app",
        description="Open the window of the app. Without any command, 'anima-merger' does the "
        "same when the computer has a display (on Linux: DISPLAY or WAYLAND_DISPLAY set); "
        "otherwise it prints this help.",
    )
    return parser, inspect_parser, blockmap_parser, add_operation_parsers(commands)


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser, inspect_parser, blockmap_parser, operations = build_parsers()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        raise SystemExit(EXIT_USAGE)
    if args.command == "inspect" and args.overwrite and args.csv is None:
        inspect_parser.error("--overwrite only makes sense together with --csv FILE")
    if args.command == "blockmap" and args.hash and args.out is None:
        blockmap_parser.error(
            "--hash only makes sense together with --out DIR (the hashes are written in files.csv)"
        )
    check_operation_args(args, operations)
    return args


def progress_for(
    stream: TextIO, phase: str | None = None, *, unit: Unit = "items"
) -> ProgressFn | None:
    """A callback that shows `done/total` (after the `phase` name, if given) in place, or None
    when `stream` is not a terminal. With `--events` it is always a callback: it emits progress
    events (`unit` says what the counts are)."""
    sink = active_sink()
    if sink is not None:
        return lambda done, total: sink.progress(phase, done, total, unit)
    if not stream.isatty():
        return None
    prefix = "" if phase is None else f"{phase} "

    def show(done: int, total: int) -> None:
        stream.write(f"\r{prefix}{done}/{total}")
        stream.flush()

    return show


def clear_progress(stream: TextIO) -> None:
    sink = active_sink()
    if sink is not None:  # no terminal line to clear; the last progress must not be lost
        sink.flush_progress()
    elif stream.isatty():
        stream.write(_CLEAR_LINE)
        stream.flush()


def write_text(text: str, *, stderr: bool = False, end: str = "\n") -> None:
    """The one place text is printed: `text` and `end` to stdout or stderr, or, with `--events`,
    as line events."""
    sink = active_sink()
    if sink is not None:
        sink.text("err" if stderr else "out", text + end)
        return
    print(text, end=end, file=sys.stderr if stderr else sys.stdout)


def print_error(text: str, *, error: BaseException | None = None, group: str | None = None) -> None:
    """Print the error a command stops with. Given the exception, or the group of an error kept
    as text (`guide.error_groups.GROUPS`), a reader of `--events` also learns its group, so the
    page can show the card that explains it."""
    note_error(text)  # the History keeps the last error of a failed operation
    write_text(f"{PROG}: error: {safe_text(text)}", stderr=True)
    if group is None and error is not None:
        # imported here: the guide package loads pydantic, which parsing a command must not
        from anima_merger.guide.error_groups import error_group

        group = error_group(error)
    if group is not None:
        send_error(group, text)


def print_lines(lines: Iterable[str], *, stderr: bool = False) -> None:
    """Print `lines` (already safe to show) and flush, so a closed pipe is found right here."""
    text = "\n".join(lines)
    if text:  # nothing to say: not even an empty line
        write_text(text, stderr=stderr)
    (sys.stderr if stderr else sys.stdout).flush()


def _print_result(result: InspectResult, csv_path: Path | None, *, summary_only: bool) -> None:
    if not summary_only:
        lines = report_lines(result.reports)
        if lines:
            write_text("\n".join(lines), end="\n\n")
    write_text("\n".join(format_summary(result, csv_path)))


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
                args.paths, recursive=not args.no_recursive, progress=progress_for(sys.stderr)
            )
        finally:
            clear_progress(sys.stderr)
        if args.csv is not None:
            csv_path = write_csv(result, args.csv, overwrite=args.overwrite)
        _print_result(result, csv_path, summary_only=args.summary_only)
        sys.stdout.flush()  # a closed pipe is found here, not at interpreter exit
    except KeyboardInterrupt:
        write_text(_cancel_text(args.csv is not None, csv_path), stderr=True)
        return EXIT_CANCELLED
    except AnimaMergerError as exc:
        print_error(str(exc), error=exc)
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


def _escape_unencodable_text() -> None:
    """Make stdout and stderr write what their encoding cannot represent as `\\uXXXX` escapes.

    A file name with Japanese characters on a Latin-1 terminal must be shown escaped, not end
    the run with a traceback. Streams without `reconfigure` (test captures) are left as they are.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="backslashreplace")


def _recorded(args: argparse.Namespace) -> bool:
    """True for a run the History records: an operation, not a `--check` (it writes nothing)."""
    return args.command in RECORDED_COMMANDS and not getattr(args, "check", False)


def _lazy_runner(command: str) -> Callable[[argparse.Namespace], int] | None:
    """The `run_*` function of a command that needs torch, imported only now (it takes seconds)."""
    if command not in _LAZY_COMMANDS:
        return None
    module, name = _LAZY_COMMANDS[command]
    return cast(Callable[[argparse.Namespace], int], getattr(import_module(module), name))


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit code.

    With the global option `--events` the output is a stream of JSON events (see `cli_events`)
    that ends with an `exit` event.
    """
    if argv is None and len(sys.argv) == 1 and display_available(sys.platform, os.environ):
        argv = ["gui"]  # `anima-merger` alone opens the window when there is a display
    if wants_events(sys.argv[1:] if argv is None else argv):
        return run_with_events(lambda: _main(argv))
    return _main(argv)


def _main(argv: Sequence[str] | None) -> int:
    _escape_unencodable_text()
    try:
        args = _parse(argv)
    except SystemExit as exit_request:  # help, version and usage errors end the parse
        return exit_request.code if isinstance(exit_request.code, int) else EXIT_USAGE
    try:
        try:
            runner = _lazy_runner(args.command)  # Ctrl+C here: torch is still loading
        except KeyboardInterrupt:
            print_lines(["Cancelled; nothing was written."], stderr=True)
            return EXIT_CANCELLED
        if runner is None:
            return _inspect(args)
        if not _recorded(args):
            return runner(args)
        recorder = import_module("anima_merger.cli_history_record")  # pydantic: only now
        tokens = sys.argv[1:] if argv is None else argv
        return cast(int, recorder.run_recorded(args, tokens, runner))
    except BrokenPipeError:
        _discard_stdout()
        return EXIT_PIPE_CLOSED
