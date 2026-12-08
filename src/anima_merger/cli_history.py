"""The `anima-merger history` command: the History from the terminal.

The entries of the operations are written by the commands themselves (`cli_history_record`);
`add` writes the entries of files the user adds (`history.add_file`). Showing never creates the
History file.
"""

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

from anima_merger import __version__
from anima_merger.cli import EXIT_BAD_INPUT, EXIT_OK, print_lines
from anima_merger.cli_format import safe_text
from anima_merger.cli_history_format import add_lines, journal_warnings, list_lines, show_lines
from anima_merger.cli_history_parser import DEFAULT_LIMIT
from anima_merger.cli_history_record import current_settings, journal_path, made_journal_path
from anima_merger.cli_run import guarded
from anima_merger.core.errors import AnimaMergerError
from anima_merger.history.add_file import add_files
from anima_merger.history.journal import Journal, load_journal
from anima_merger.history.search import HistoryQuery, find_entry, search
from anima_merger.library.index_file import index_path_for, load_index
from anima_merger.library.named_files import KnownFile, known_files

NO_LIBRARY = (
    "warning: the LoRA Library could not be read ({reason}), so the models named by the files "
    "are looked for only beside them"
)

CANCELLED = "Cancelled."


def _journal() -> Journal:
    journal = load_journal(journal_path())
    print_lines(journal_warnings(journal), stderr=True)
    return journal


def _show_list(query: HistoryQuery, limit: int) -> int:
    journal = _journal()
    shown = search(journal.entries, query, limit=limit)
    print_lines(list_lines(shown, len(journal.entries)))
    return EXIT_OK


def _list(args: argparse.Namespace) -> int:
    query = HistoryQuery(text=args.search, outcome=args.outcome, command=args.only_command)
    return _show_list(query, args.limit)


def _search(args: argparse.Namespace) -> int:
    return _show_list(HistoryQuery(text=args.text), args.limit)


def _show(args: argparse.Namespace) -> int:
    print_lines(show_lines(find_entry(_journal().entries, args.entry_id)))
    return EXIT_OK


def _known() -> tuple[KnownFile, ...]:
    """The files of the Library index; none, with a warning, when it cannot be read."""
    try:
        path = index_path_for(current_settings(), sys.platform, os.environ, Path.home())
        return known_files(load_index(path))
    except (AnimaMergerError, OSError) as exc:
        print_lines([NO_LIBRARY.format(reason=safe_text(str(exc)))], stderr=True)
        return ()


def _add(args: argparse.Namespace) -> int:
    outcomes = add_files(made_journal_path(), args.files, known=_known(), app_version=__version__)
    done, refused = add_lines(outcomes)
    print_lines(done)
    print_lines(refused, stderr=True)
    return EXIT_BAD_INPUT if refused else EXIT_OK


_ACTIONS: dict[str, Callable[[argparse.Namespace], int]] = {
    "list": _list,
    "search": _search,
    "show": _show,
    "add": _add,
}


def run_history(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    action = _ACTIONS.get(args.action) if args.action else None
    if action is None:
        return guarded(lambda: _show_list(HistoryQuery(), DEFAULT_LIMIT), cancelled=CANCELLED)
    return guarded(lambda: action(args), cancelled=CANCELLED)
