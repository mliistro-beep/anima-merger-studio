"""The `anima-merger generate` command: make one image with a checkpoint and LoRAs.

Imported by `cli` only when the command is used. The image is made by a script that runs in the
Python of the runtime venv (torch, sd-scripts); this module prepares everything that does not need
them and runs it as a child process, reading its lines (`preview/run_process.py`).

Order of the run: what is found out first (`cli_generate_plan`: the checkpoint, the values, the
LoRAs, the models, the runtime, the destination, the memory), what was understood is printed, any
problem stops the run before something slow starts; then the hashes of the files for the
metadata (unless `--no-hash`), then the script. With `--check` the run stops after the first
step. Ctrl+C (or SIGTERM, SIGHUP) while the script works stops it and what it started (asked to
end, killed after a few seconds), removes the unfinished image this run created and exits with
130; any other end without the image is exit 1 with what the script reported. Only the unfinished
file that the script said it created is removed, and never a finished image that could not take
its name (`KEPT`: it stays as `.partial` and the message says where). The image is never written
over a file that exists.
"""

import argparse
from pathlib import Path

import anima_merger
from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_CANCELLED,
    EXIT_OK,
    EXIT_USAGE,
    print_error,
    print_lines,
)
from anima_merger.cli_format import safe_text
from anima_merger.cli_generate_errors import GenerationFailed
from anima_merger.cli_generate_format import (
    CANCELLED,
    CANCELLED_AFTER_IMAGE,
    CANCELLED_KEPT,
    KEPT_IMAGE,
    NOT_STARTED,
    check_summary,
    failure_message,
    note_lines,
    summary_lines,
    written_image_line,
)
from anima_merger.cli_generate_hashes import file_hashes
from anima_merger.cli_generate_output import published, remove_unfinished, written
from anima_merger.cli_generate_plan import Hooks, Plan, make_plan
from anima_merger.cli_generate_report import Reporter
from anima_merger.cli_run import guarded, size_of
from anima_merger.preview.command import Launch, generation_launch
from anima_merger.preview.image_metadata import image_metadata
from anima_merger.preview.request import GenerationRequestError
from anima_merger.preview.run_process import RunResult, Spawn, run_child, spawn_process
from anima_merger.preview.script_run import partial_path

# What the run asks the outside world; the tests replace them.
_HOOKS = Hooks()
_SPAWN: Spawn = spawn_process


def _launch(plan: Plan, args: argparse.Namespace) -> Launch:
    """The script to run, with the hashes of the files in the metadata unless `--no-hash`."""
    encoder, vae, output = plan.files
    hashes = None if args.no_hash else file_hashes(plan.request)
    metadata = image_metadata(plan.request, anima_merger.__version__, hashes)
    return generation_launch(
        plan.context.paths,
        plan.request,
        text_encoder=encoder,
        vae=vae,
        output=output,
        metadata=metadata,
        gpu_index=plan.context.settings.gpu_index,
    )


def _finished(result: RunResult, output: Path, reporter: Reporter) -> int:
    """The exit code of a script that ended: the image is there, or the reason it is not."""
    if reporter.kept:
        raise GenerationFailed(
            KEPT_IMAGE.format(output=safe_text(str(output)), partial=_shown_partial(output))
        )
    if result.exit_code == 0 and result.image is not None and written(output):
        print_lines([written_image_line(output, size_of(output))])
        return EXIT_OK
    raise GenerationFailed(failure_message(result, written(output)))


def _shown_partial(output: Path) -> str:
    return safe_text(str(partial_path(output)))


def _cancelled(output: Path, reporter: Reporter) -> int:
    """Ctrl+C or a signal while the script worked: it was stopped; say what is on disk."""
    if reporter.kept:
        text = CANCELLED_KEPT.format(partial=_shown_partial(output))
    elif published(output, saved=reporter.saved, created=reporter.partial_created):
        # the image of this run was named just before the script was stopped
        text = CANCELLED_AFTER_IMAGE.format(path=safe_text(str(output)))
    else:
        text = CANCELLED
    print_lines([text], stderr=True)
    return EXIT_CANCELLED


def _leftover_warning(partial: Path | None) -> None:
    if partial is not None:
        print_lines(
            [f"warning: the unfinished file {partial} could not be removed; delete it by hand"],
            stderr=True,
        )


def _run_script(plan: Plan, launch: Launch) -> int:
    """Run the script and read it; the unfinished image this run created is removed, whatever
    the end, unless it holds a finished image that could not take its name."""
    output = plan.files[2]
    texts = frozenset(text for lora in plan.loras for _kind, text in lora.notes)
    reporter = Reporter(texts)
    try:
        result = run_child(_SPAWN, launch, reporter)
    except KeyboardInterrupt:
        reporter.finish()
        return _cancelled(output, reporter)
    finally:
        reporter.finish()
        _leftover_warning(
            remove_unfinished(output, created=reporter.partial_created, kept=reporter.kept)
        )
    return _finished(result, output, reporter)


def _generate(args: argparse.Namespace) -> int:
    try:
        plan = make_plan(args, _HOOKS)
    except GenerationRequestError as exc:  # values out of their limits: a usage error
        print_error(str(exc))
        return EXIT_USAGE
    print_lines(plan.context.warnings, stderr=True)
    print_lines([*summary_lines(plan), *note_lines(plan)])
    for problem in plan.problems:
        print_error(problem)
    if args.check:
        print_lines([check_summary(len(plan.problems))])
        return EXIT_BAD_INPUT if plan.problems else EXIT_OK
    if plan.problems:
        print_lines([NOT_STARTED], stderr=True)
        return EXIT_BAD_INPUT
    return _run_script(plan, _launch(plan, args))


def run_generate(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _generate(args), cancelled=CANCELLED)
