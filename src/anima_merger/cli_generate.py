"""The `anima-merger generate` command: make one image with a checkpoint and LoRAs.

Imported by `cli` only when the command is used. The image is made by a script that runs in the
Python of the runtime venv (torch, sd-scripts); this module prepares everything that does not need
them and runs it as a child process, reading its lines (`preview/run_process.py`).

Order of the run: what is found out first (`cli_generate_plan`: the checkpoint, the values, the
LoRAs, the models, the runtime, the destination, the memory), what was understood is printed, any
problem stops the run before something slow starts; then the hashes of the files for the metadata
(unless `--no-hash`), then the script. With `--merge` the merge travels to the script in a private
file of the `work` folder (`preview/merge_job.py`), which the app removes at the end of the run,
whatever the end. With `--check` the run stops after the first step. Ctrl+C (or SIGTERM, SIGHUP)
while the script works stops it and what it started (asked to end, killed after a few seconds),
removes the unfinished image this run created and exits with 130; any other end without the image
is exit 1 with what the script reported. Only the unfinished file that the script said it created
is removed, and never a finished image that could not take its name (`KEPT`: it stays as
`.partial` and the message says where). The image is never written over a file that exists.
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
from anima_merger.cli_generate_merge_text import keep_lines
from anima_merger.cli_generate_output import published, remove_unfinished, written
from anima_merger.cli_generate_plan import Hooks, Plan, make_plan
from anima_merger.cli_generate_report import Reporter
from anima_merger.cli_op_report import announce
from anima_merger.cli_run import guarded, size_of
from anima_merger.core.merge_snapshot import take_stamps
from anima_merger.preview.command import Launch, generation_launch
from anima_merger.preview.image_metadata import ImageMetadata, image_metadata
from anima_merger.preview.merge_job import (
    create_job_file,
    merge_job_of,
    remove_job_file,
    remove_stale_job_files,
    stamps_of,
)
from anima_merger.preview.request import GenerationRequestError
from anima_merger.preview.run_process import RunResult, Spawn, run_child, spawn_process
from anima_merger.preview.script_run import partial_path

# What the run asks the outside world; the tests replace them.
_HOOKS = Hooks()
_SPAWN: Spawn = spawn_process


def _metadata(plan: Plan, args: argparse.Namespace) -> ImageMetadata:
    """The texts of the image, with the hashes of the files unless `--no-hash`."""
    hashes = None if args.no_hash else file_hashes(plan.request)
    return image_metadata(plan.request, anima_merger.__version__, hashes)


def _launch(plan: Plan, metadata: ImageMetadata, merge_job: Path | None) -> Launch:
    """The script to run; `merge_job` is the file that holds the merge, when there is one."""
    encoder, vae, output = plan.files
    return generation_launch(
        plan.context.paths,
        plan.request,
        text_encoder=encoder,
        vae=vae,
        output=output,
        metadata=metadata,
        gpu_index=plan.context.settings.gpu_index,
        merge_job=merge_job,
    )


def _finished(result: RunResult, plan: Plan, reporter: Reporter) -> int:
    """The exit code of a script that ended: the image is there, or the reason it is not."""
    output = plan.files[2]
    if reporter.kept:
        raise GenerationFailed(
            KEPT_IMAGE.format(output=safe_text(str(output)), partial=_shown_partial(output))
        )
    if result.exit_code == 0 and result.image is not None and written(output):
        use = plan.request.merge
        print_lines(
            [written_image_line(output, size_of(output)), *([] if use is None else keep_lines(use))]
        )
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


def leftover_warning(partial: Path | None) -> None:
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
        leftover_warning(
            remove_unfinished(output, created=reporter.partial_created, kept=reporter.kept)
        )
    return _finished(result, plan, reporter)


def remove_run_file(path: Path | None) -> None:
    """The file that carried the merge is this run's own: it is removed whatever the end."""
    if path is not None and not remove_job_file(path):
        print_lines(
            [f"warning: the file {path} could not be removed; delete it by hand"], stderr=True
        )


def clean_work_folder(work_dir: Path) -> None:
    """The job files that earlier runs left behind (older than a day) are removed."""
    for path in remove_stale_job_files(work_dir):
        print_lines(
            [f"warning: the old file {path} could not be removed; delete it by hand"], stderr=True
        )


def _start(plan: Plan, args: argparse.Namespace) -> int:
    """The stamps of the sources, the hashes, the file of the merge (when there is one) and the
    script. The stamps come first: a source that changes while it is hashed is then found by the
    script, which compares them with the files before it merges."""
    use = plan.request.merge
    stamps = () if use is None else stamps_of(take_stamps(use.sources))
    metadata = _metadata(plan, args)
    job = None
    try:
        if use is not None:
            blocks = plan.request.blocks
            clean_work_folder(plan.context.paths.work_dir)
            job = create_job_file(
                plan.context.paths.work_dir, merge_job_of(use, blocks=blocks, stamps=stamps)
            )
        return _run_script(plan, _launch(plan, metadata, job))
    finally:
        remove_run_file(job)


def _generate(args: argparse.Namespace) -> int:
    try:
        plan = make_plan(args, _HOOKS)
    except GenerationRequestError as exc:  # values out of their limits: a usage error
        print_error(str(exc), error=exc)
        return EXIT_USAGE
    print_lines(plan.context.warnings, stderr=True)
    if plan.merge is not None:
        announce(plan.merge.report.findings)
    print_lines([*summary_lines(plan), *note_lines(plan)])
    for problem in plan.problems:
        print_error(problem, group="preview")  # a file, the memory or a value of the run
    if args.check:
        print_lines([check_summary(len(plan.problems))])
        return EXIT_BAD_INPUT if plan.problems else EXIT_OK
    if plan.problems:
        print_lines([NOT_STARTED], stderr=True)
        return EXIT_BAD_INPUT
    return _start(plan, args)


def run_generate(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _generate(args), cancelled=CANCELLED)
