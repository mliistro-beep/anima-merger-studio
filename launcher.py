#!/usr/bin/env python3
"""Start Anima Merger Studio from this folder with the Python of the system.

    python3 launcher.py [ARGUMENTS OF anima-merger...]

The first start installs what the app needs in its data folder (a Python environment, torch,
sd-scripts: several GB, see `anima-merger setup --help`); later starts only run the app. It
needs Python 3.12 or newer with venv support, and git. No package is imported before the
version of Python is checked, and nothing outside the standard library is used here.

The app keeps all its data in `data` beside this file. When an earlier version left its data in
the folders of the system, the first start asks whether to copy them; these options, given
first, answer without the question:

    python3 launcher.py --move-old-data     copy them into `data`, then start
    python3 launcher.py --start-fresh       start without them (they stay where they are)
    python3 launcher.py --remove-old-data   delete the old folders, after a question

To remove the app and everything it wrote (its folder with `data`, and the old folders of the
system), leaving the LoRA, model, image and output folders of your own:

    python3 launcher.py --uninstall

On Linux, to start it from the menu of the applications like any other program:

    python3 launcher.py --add-to-menu
"""

import os
import sys
from pathlib import Path

MIN_PYTHON = (3, 12)


def main() -> int:
    if sys.version_info < MIN_PYTHON:
        # Percent formatting on purpose: an old Python must be able to read this file and say so.
        found = "%d.%d" % sys.version_info[:2]  # noqa: UP031
        text = (
            "Error: Anima Merger Studio needs Python %d.%d or newer, and this is Python %s. "
            "Install a newer Python (on Debian/Ubuntu: sudo apt install python3 python3-venv) "
            "and start the launcher with it.\n"
        )
        sys.stderr.write(text % (MIN_PYTHON + (found,)))  # noqa: UP031
        return 1
    app_source = Path(__file__).resolve().parent
    sys.path.insert(0, str(app_source / "src"))
    from anima_merger.bootstrap.launch import launch  # noqa: PLC0415 - after the version check

    return launch(sys.argv[1:], app_source, os.environ, Path.home())


if __name__ == "__main__":
    sys.exit(main())
