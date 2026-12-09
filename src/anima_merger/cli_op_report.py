"""What the LoRA commands (`lora-merge`, `lora-resize`, `extract`) print the same way: the findings
of a check, the disk space line and the CSV table written after the work."""

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from anima_merger import cli_events as events
from anima_merger.cli import EXIT_BAD_INPUT, EXIT_OK, print_error, print_lines
from anima_merger.cli_format import safe_text
from anima_merger.cli_op_format import finding_text, space_line, warning_lines, written_line
from anima_merger.cli_run import failure_text, free_space, size_of
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.safety_types import Finding, SafetyReport

DISK_FULL = "not enough free disk space"


def announce(findings: Iterable[Finding]) -> None:
    """Send each finding as a `finding` event for a program that reads `--events` (the app shows
    it with its explanation); without `--events` nothing happens. The text is printed apart."""
    for found in findings:
        events.finding(found.level.value, found.code.value, found.reliability.value, found.message)


def report_findings(
    report: SafetyReport, *, already: Sequence[str] = (), extra: Sequence[str] = ()
) -> list[str]:
    """Print the warnings of `report` not in `already` (with their reliability label) on the
    output, then the `extra` texts not shown yet, and the errors on the error stream. Return all
    the warning texts shown so far, `already` included, so that a later report can skip them."""
    announce(report.findings)
    new_findings = [f for f in report.warnings if f.message not in already]
    print_lines(f"warning: {finding_text(f)}" for f in new_findings)
    shown = [*already, *(f.message for f in new_findings)]
    new_texts = [text for text in extra if text not in shown]
    print_lines(warning_lines(new_texts))
    for finding in report.errors:
        print_error(finding_text(finding))
    return [*shown, *new_texts]


def check_disk_space(
    subject: str, needed: int, dest: Path, *, exact: bool
) -> tuple[str, list[str]]:
    """The disk space line for the `subject` and the problems (the folder of the output must
    exist); `exact` is False when `needed` is the largest the result can be."""
    _, free = free_space(dest.parent)
    line = space_line(subject, needed, free, dest.parent, exact=exact)
    if free >= needed:
        return line, []
    return line, [
        f"{DISK_FULL} in {dest.parent} for the {subject}. Free some space or choose another folder"
    ]


def write_report_file(
    write: Callable[[], Path], *, kind: str, lora: Path | None, advice: str
) -> int:
    """Write a file of the report (`kind` is `CSV` or `JSON`) with `write` and return the exit
    code. `lora` is the LoRA already published, which stays when the file cannot be written;
    `advice` says what to do to get the file."""
    try:
        path = write()
    except (AnimaMergerError, OSError) as exc:
        kept = (
            "" if lora is None else f" The LoRA is kept and not touched ({safe_text(str(lora))})."
        )
        print_error(f"the {kind} was not written: {failure_text(exc)}.{kept} {advice}", error=exc)
        return EXIT_BAD_INPUT
    print_lines([written_line(path, size_of(path), label=f"{kind} written")])
    return EXIT_OK


def write_table(
    writer: Callable[..., Path],
    columns: tuple[str, ...],
    rows: list[list[str]],
    csv_dest: Path | None,
    *,
    lora: Path | None,
    advice: str,
) -> int:
    """Write the CSV with `writer` if one was asked for and return the exit code. `lora` is the
    LoRA already published, which stays when the table cannot be written; `advice` says what to
    do to get the table."""
    if csv_dest is None:
        return EXIT_OK
    return write_report_file(
        lambda: writer(columns, rows, csv_dest), kind="CSV", lora=lora, advice=advice
    )
