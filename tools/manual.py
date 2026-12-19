"""Write the generated part of the user manual (M5f5). A development tool: not part of the
installed app.

Usage, from the folder of the app, with the development venv:

    .venv/bin/python tools/manual.py [--check] [--root DOCS/manual]

It builds the real window offscreen, with settings of its own in a temporary folder (the user's
setup is never read or touched), collects the cards of the "?" buttons of each page
(`ui.manual_keys`) and writes the options of each page, as the guide explains them, between the
two markers of `DOCS/manual/<language>/<page>.md` (`guide.manual`). The text written by hand
around the markers is kept. With `--check` nothing is written: the pages that are out of date are
listed and the exit code is 1. The test `tests/e2e/test_manual_drift.py` makes the same check.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

APP_FOLDER = Path(__file__).resolve().parent.parent


def _isolate(folder: Path) -> None:
    """Settings, Library and History of the run in `folder`, the window offscreen. The app
    folder variable points there too, so the settings file is in `folder` on every system (on
    Windows and macOS the XDG variables are not read)."""
    os.environ["ANIMA_MERGER_HOME"] = str(folder)
    os.environ["ANIMA_MERGER_DATA_DIR"] = str(folder / "data")
    os.environ["XDG_CONFIG_HOME"] = str(folder / "config")
    os.environ["XDG_DATA_HOME"] = str(folder / "share")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"


def _collect(folder: Path) -> dict[str, tuple[str, ...]]:
    # Imported only now: the environment above decides where the app keeps its files.
    from anima_merger.main import create_application, create_window
    from anima_merger.runtime.data_dir import settings_file
    from anima_merger.runtime.settings import Settings, save_settings
    from anima_merger.ui.language_setup import setup_language
    from anima_merger.ui.manual_keys import page_help_keys

    settings_path = settings_file(sys.platform, os.environ, Path.home())
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    save_settings(settings_path, Settings(explanation_language="en", accepted_notice=1))
    app = create_application()
    setup_language(app, settings_path, "en_US")
    window = create_window()
    try:
        return dict(page_help_keys(window))
    finally:
        window.close()
        app.processEvents()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the generated part of the manual.")
    parser.add_argument("--root", type=Path, default=APP_FOLDER / "DOCS" / "manual")
    parser.add_argument("--check", action="store_true", help="only list the pages out of date")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="anima-manual-") as scratch:
        _isolate(Path(scratch))
        try:
            keys_by_page = _collect(Path(scratch))
        except LookupError as problem:
            return _fail(f"the cards of the pages cannot be read ({problem})")
    from anima_merger.guide.manual import ManualError, pages_out_of_date

    try:
        changed = pages_out_of_date(args.root.resolve(), keys_by_page)
    except ManualError as problem:
        return _fail(str(problem))
    if not args.check:
        try:
            _write_all(changed)
        except OSError as problem:
            return _fail(f"a page cannot be written ({problem}); no page was replaced")
    verb = "Out of date" if args.check else "Written"
    for path in changed:
        print(f"{verb}: {path}")  # noqa: T201 - a development tool
    return 1 if args.check and changed else 0


def _fail(problem: str) -> int:
    print(f"The manual cannot be written: {problem}", file=sys.stderr)  # noqa: T201
    return 2


def _write_all(pages: dict[Path, str]) -> None:
    """Every page to a `.partial` file first, then each renamed over its page: a failure while
    writing leaves every page as it was."""
    partials = {path: path.with_name(path.name + ".partial") for path in pages}
    try:
        for path, text in pages.items():
            partials[path].write_text(text, encoding="utf-8")
    except OSError:
        for partial in partials.values():
            partial.unlink(missing_ok=True)
        raise
    for path, partial in partials.items():
        os.replace(partial, path)


if __name__ == "__main__":
    sys.exit(main())
