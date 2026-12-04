"""The `anima-merger history` command: the History from the terminal.

The History is only read here; the entries are written by the operation commands themselves
(`cli_history_record`). Showing never creates the History file.
"""

import argparse
from collections.abc import Callable

from anima_merger.cli import EXIT_OK, print_lines
from anima_merger.cli_history_format import journal_warnings, list_lines, show_lines
from anima_merger.cli_history_parser import DEFAULT_LIMIT
from anima_merger.cli_history_record import journal_path
from anima_merger.cli_run import guarded
from anima_merger.history.journal import Journal, load_journal
from anima_merger.history.search import HistoryQuery, find_entry, search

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


_ACTIONS: dict[str, Callable[[argparse.Namespace], int]] = {
    "list": _list,
    "search": _search,
    "show": _show,
}


def run_history(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    action = _ACTIONS.get(args.action) if args.action else None
    if action is None:
        return guarded(lambda: _show_list(HistoryQuery(), DEFAULT_LIMIT), cancelled=CANCELLED)
    return guarded(lambda: action(args), cancelled=CANCELLED)
