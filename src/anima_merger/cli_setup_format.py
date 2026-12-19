"""The text of the `setup` command: its help, the places it shows and the lines of a run."""

from pathlib import Path

from anima_merger.bootstrap.plan import InstallPlan
from anima_merger.cli_format import safe_text
from anima_merger.runtime.data_dir import DATA_DIR_ENV

SETUP_SUMMARY = "install what the previews need (Python environment, sd-scripts, torch)"

SETUP_DESCRIPTION = f"""\
Install the runtime of the app in its data folder: a separate Python environment, the generation
code sd-scripts at a fixed version, torch with the libraries it needs (several GB, the longest
step) and a copy of the app; at the end, check that torch sees the graphics card. Only the
previews need all this: merging, analysis and every other command work without it.

The system must already have Python 3.12 or newer with venv support and git; if one is missing
the command says what to install and does nothing. Only what is missing is installed: if the
installation is interrupted (Ctrl+C, the network, a full disk), run the command again to resume
from the step that was not finished. After an update of the app it installs the new copy only.

Without a usable NVIDIA card the last check does not pass: the installation is complete all the
same and the exit code is 0, with a warning that the previews will not work.

The data folder is {DATA_DIR_ENV} if that variable is set, else the folder saved in the
settings file (--data-dir saves it), else 'data' in the folder of the app when it is started with
launcher.py (the default of the system for a development install). A folder the command creates
is private to you; a folder that belongs to another user is refused, because that user could
change what the app runs. Every line the steps print is shown and saved in a log file in the
data folder (logs/setup-DATE.log).

Reliability: certain for the steps and the resume; the time and the disk space depend on the
network and on the versions pip chooses.
"""

SETUP_EXIT_CODES = """\
exit codes:
  0    nothing was missing, or everything missing was installed (also when only the GPU check
       did not pass: read the warning); with --check, always, when the places could be read
  1    a tool is missing, the settings file or the data folder cannot be used, or a step failed
       (the message names the log file)
  2    wrong command line
  130  cancelled with Ctrl+C; run the command again to resume
"""

CANCELLED = "Cancelled. Run 'anima-merger setup' again to resume from the step that was stopped."
NOTHING_TO_INSTALL = "Nothing to install: the runtime is complete."
COMPLETED = "Installation completed."


def place_lines(settings_file: Path, data_dir: Path, source: str) -> list[str]:
    """Where the settings and the data are; `source` says what chose the data folder."""
    return [
        f"Settings file: {safe_text(str(settings_file))}",
        f"Data folder:   {safe_text(str(data_dir))} ({source})",
    ]


def check_lines(plan: InstallPlan, *, gpu_check_passed: bool) -> list[str]:
    """What `--check` says about the plan."""
    lines: list[str] = []
    if plan.steps:
        lines.append(f"Missing steps ({len(plan.steps)}):")
        lines.extend(f"  - {step.title}" for step in plan.steps)
    else:
        lines.append("Nothing is missing: the runtime is complete.")
    lines.append(
        "GPU check: passed"
        if gpu_check_passed
        else "GPU check: not passed yet (the previews are not sure to work)"
    )
    if plan.steps and plan.problems:
        lines.append(f"Problems ({len(plan.problems)}):")
        lines.extend(f"  - {safe_text(problem)}" for problem in plan.problems)
    if plan.steps:
        lines.append("Nothing was installed (--check). Run 'anima-merger setup' to install.")
    return lines
