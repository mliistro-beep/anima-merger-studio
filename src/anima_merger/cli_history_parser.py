"""The parser of the `history` command. Only argparse and the help texts: building it is instant."""

import argparse
from pathlib import Path
from typing import Any, Final

from anima_merger.cli_history_help import (
    ADD_FILES_HELP,
    ADD_SUMMARY,
    COMMAND_HELP,
    HISTORY_DESCRIPTION,
    HISTORY_EXIT_CODES,
    HISTORY_SUMMARY,
    LIMIT_HELP,
    OUTCOME_HELP,
    SEARCH_HELP,
    SEARCH_TEXT_HELP,
    SHOW_ID_HELP,
)

DEFAULT_LIMIT: Final = 20
OUTCOME_CHOICES: Final = ("finished", "failed", "cancelled")  # as `history.model.OUTCOMES`


def _limit(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(f"the limit must be a whole number, 0 or more: {text!r}")
    return value


def _add_limit(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--limit", type=_limit, default=DEFAULT_LIMIT, metavar="N", help=LIMIT_HELP)


def add_history_parser(commands: Any, command_names: tuple[str, ...]) -> argparse.ArgumentParser:
    """Add the `history` command and its actions to `commands`; `command_names` are the
    commands the History records (for `--command`)."""
    parser: argparse.ArgumentParser = commands.add_parser(
        "history",
        help=HISTORY_SUMMARY,
        description=HISTORY_DESCRIPTION,
        epilog=HISTORY_EXIT_CODES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    actions = parser.add_subparsers(dest="action", metavar="ACTION")
    listing = actions.add_parser("list", help="the entries, newest first, with filters")
    _add_limit(listing)
    listing.add_argument("--outcome", choices=OUTCOME_CHOICES, help=OUTCOME_HELP)
    listing.add_argument("--command", choices=command_names, dest="only_command", help=COMMAND_HELP)
    listing.add_argument("--search", metavar="TEXT", default="", help=SEARCH_HELP)
    search = actions.add_parser("search", help="the entries that hold a text")
    search.add_argument("text", metavar="TEXT", help=SEARCH_TEXT_HELP)
    _add_limit(search)
    show = actions.add_parser("show", help="everything about one entry")
    show.add_argument("entry_id", metavar="ID", help=SHOW_ID_HELP)
    add = actions.add_parser("add", help=ADD_SUMMARY)
    add.add_argument("files", metavar="FILE", nargs="+", type=Path, help=ADD_FILES_HELP)
    return parser
