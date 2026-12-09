"""The rows of the list of findings a page shows: what was found, and the card that explains it.

A finding comes either from the core, read in a thread of the app (Analysis, Compatibility), or as
a `finding` event of a job (`jobs.events.FindingEvent`). Both give the same row: the level and the
reliability label in the language of the app, the message of the core (in English, like the other
texts of the core for now), and the key of its guide card (`guide.findings`). A code that this
version does not know (a newer child) has no card. The error a job or a read stopped with is a row
too, explained by the card of its group (`guide.error_groups`). No Qt here.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from anima_merger.cli_op_format import RELIABILITY_LABELS
from anima_merger.core.lora_analysis_types import LoraAnalysis
from anima_merger.core.safety_types import Code, Finding, Level, Reliability
from anima_merger.guide.error_groups import GROUPS, error_group, error_key
from anima_merger.guide.findings import finding_key
from anima_merger.i18n import N_, t
from anima_merger.jobs.events import ErrorEvent, FindingEvent
from anima_merger.jobs.queue import JobSnapshot
from anima_merger.viewmodel.analysis_run import AnalysisResult

_TEXTS = {
    Level.WARNING: N_("Warning [{label}]: {message}"),
    Level.ERROR: N_("Error [{label}]: {message}"),
}
_ERROR_TEXT = N_("Error: {message}")
_CODES = {code.value: code for code in Code}


@dataclass(frozen=True)
class FindingRow:
    text: str
    card_key: str | None  # None: no card explains it


def _row(level: Level, code: Code | None, reliability: Reliability, message: str) -> FindingRow:
    text = t(_TEXTS[level], label=RELIABILITY_LABELS[reliability], message=message)
    return FindingRow(text, None if code is None else finding_key(level, code))


def rows_of_findings(findings: Iterable[Finding]) -> tuple[FindingRow, ...]:
    """The rows of findings of the core, in order."""
    return tuple(_row(f.level, f.code, f.reliability, f.message) for f in findings)


def rows_of_events(events: Iterable[FindingEvent]) -> tuple[FindingRow, ...]:
    """The rows of the findings a job reported, in order."""
    return tuple(
        _row(Level(e.level), _CODES.get(e.code), Reliability(e.reliability), e.message)
        for e in events
    )


def rows_of_errors(events: Iterable[ErrorEvent]) -> tuple[FindingRow, ...]:
    """The rows of the errors a job stopped with: the card of their group (none for a group this
    version does not know)."""
    return tuple(
        FindingRow(
            t(_ERROR_TEXT, message=e.message), error_key(e.group) if e.group in GROUPS else None
        )
        for e in events
    )


def rows_of_job(job: JobSnapshot) -> tuple[FindingRow, ...]:
    """What an ended job found, then the errors it stopped with."""
    return rows_of_events(job.findings) + rows_of_errors(job.errors)


def rows_of_error(error: BaseException, text: str) -> tuple[FindingRow, ...]:
    """The row of an error read in the app (no job), shown as `text`; none when no card explains
    it (a form value, an error of another kind)."""
    group = error_group(error)
    return () if group is None else (FindingRow(t(_ERROR_TEXT, message=text), error_key(group)),)


def analysis_findings(result: AnalysisResult | None) -> tuple[Finding, ...]:
    """The findings of an analysis: only the analysis of a LoRA has some (a checkpoint and a
    comparison report their facts in the text)."""
    if result is None or not isinstance(result.analysis, LoraAnalysis):
        return ()
    return result.analysis.findings
