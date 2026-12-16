"""The parser of `anima-merger license` (kept apart: `cli_license` imports `cli`)."""

import argparse
from typing import Any

LICENSE_SUMMARY = "the license of the app, the notice Before you start and the credits"
_FULL_HELP = "also print the full text of the GNU General Public License"


def add_license_parser(commands: Any) -> argparse.ArgumentParser:
    parser: argparse.ArgumentParser = commands.add_parser(
        "license",
        help=LICENSE_SUMMARY,
        description="Show the version, the author and the license of the app, the notice "
        "'Before you start' (in the language of the explanations) and the credits. Nothing is "
        "asked nor saved.",
    )
    parser.add_argument("--full", action="store_true", help=_FULL_HELP)
    return parser
