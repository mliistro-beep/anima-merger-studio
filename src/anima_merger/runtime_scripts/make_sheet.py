"""Build the sheets of a grid that is already made, without loading any model.

Run as `python -m anima_merger.runtime_scripts.make_sheet --sheet_job FILE` by the Python of the
runtime venv (Pillow is there). It imports neither torch nor sd-scripts, so it takes seconds. The
job file (`preview/grid_sheet_job.py`) is read as untrusted data. It says `SHEET: path` for each
sheet written and `ERROR: text` for what went wrong.
"""

import sys

from anima_merger.preview.grid_script import parse_sheet_options
from anima_merger.preview.grid_sheet_job import read_sheet_job_file
from anima_merger.preview.merge_job import MergeJobError
from anima_merger.preview.script_run import EXIT_FAILED
from anima_merger.runtime_scripts.sheet_draw import MAX_ERROR_CHARS, build_sheets


def say(kind: str, text: str) -> None:
    print(f"{kind}: {text}", flush=True)  # noqa: T201 - the script reports through stdout


def main() -> int:
    options = parse_sheet_options(sys.argv[1:])
    try:
        job = read_sheet_job_file(options.sheet_job)
    except MergeJobError as error:
        say("ERROR", " ".join(str(error).split())[:MAX_ERROR_CHARS])
        return EXIT_FAILED
    return build_sheets(job, say)


if __name__ == "__main__":
    sys.exit(main())
