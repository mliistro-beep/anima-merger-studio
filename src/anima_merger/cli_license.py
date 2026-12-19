"""`anima-merger license`: version, author, license, the notice "Before you start" and the
credits. It never asks to accept anything: the terminal needs no acceptance."""

import argparse
import os
import sys
from collections.abc import Mapping
from pathlib import Path

import anima_merger
from anima_merger.about.notice import (
    APP_NAME,
    AUTHOR,
    LICENSE_NAME,
    credits_text,
    license_text,
    notice_text,
)
from anima_merger.cli import EXIT_OK, print_lines
from anima_merger.runtime.data_dir import settings_file
from anima_merger.runtime.language import language_of_settings_file

_WARRANTY = (
    "This program is free software: you can redistribute it and/or modify it under the terms of\n"
    "the GNU General Public License as published by the Free Software Foundation, either\n"
    "version 3 of the License, or (at your option) any later version. It is distributed\n"
    "WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR\n"
    "A PARTICULAR PURPOSE. The full text: anima-merger license --full"
)


def _locale_name(environ: Mapping[str, str]) -> str | None:
    """The locale of the messages, as the C library reads it: LC_ALL, LC_MESSAGES, then LANG."""
    return next(
        (environ[name] for name in ("LC_ALL", "LC_MESSAGES", "LANG") if environ.get(name)), None
    )


def license_lines(full: bool, environ: Mapping[str, str], home: Path) -> list[str]:
    settings_path = settings_file(sys.platform, environ, home)
    language = language_of_settings_file(settings_path, _locale_name(environ))
    lines = [
        f"{APP_NAME} {anima_merger.__version__}",
        f"Author: {AUTHOR}",
        f"License: {LICENSE_NAME}",
        "",
        _WARRANTY,
        "",
        notice_text(language).rstrip(),
        "",
        credits_text().rstrip(),
    ]
    if full:
        lines += ["", license_text().rstrip()]
    return lines


def run_license(args: argparse.Namespace) -> int:
    print_lines(license_lines(args.full, os.environ, Path.home()))
    return EXIT_OK
