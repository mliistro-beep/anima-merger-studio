"""The rows of the list of findings a page shows (M4.10b4): a text and the card that explains it."""

from anima_merger.core.arch.errors import NotAnimaModel
from anima_merger.core.safety_types import Code, Reliability, error, warning
from anima_merger.i18n import set_language
from anima_merger.jobs.events import ErrorEvent, FindingEvent
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.finding_rows import (
    FindingRow,
    rows_of_error,
    rows_of_events,
    rows_of_findings,
    rows_of_job,
)


def test_a_core_finding_gives_its_text_with_the_label_and_its_card() -> None:
    rows = rows_of_findings(
        [
            warning(Code.PRECISION_ZEROED, "zeroed"),
            error(Code.SHAPES_DIFFER, "shapes"),
            warning(Code.REMAP_SOURCE_ASSUMED, "guess", Reliability.TO_VERIFY),
        ]
    )
    assert rows == (
        FindingRow("Warning [certo]: zeroed", "checks.warning.precision-zeroed"),
        FindingRow("Error [certo]: shapes", "checks.error.shapes-differ"),
        FindingRow(
            "Warning [da verificare su Anima]: guess", "checks.warning.remap-source-assumed"
        ),
    )


def test_an_event_gives_the_same_row_as_the_finding() -> None:
    event = FindingEvent(
        level="warning", code="remap_source_assumed", reliability="to_verify", message="guess"
    )
    assert rows_of_events([event]) == rows_of_findings(
        [warning(Code.REMAP_SOURCE_ASSUMED, "guess", Reliability.TO_VERIFY)]
    )


def test_a_code_this_version_does_not_know_has_no_card() -> None:
    event = FindingEvent(level="error", code="from_the_future", reliability="probable", message="m")
    assert rows_of_events([event]) == (FindingRow("Error [probabile]: m", None),)


def test_the_texts_follow_the_language() -> None:
    set_language("it")  # the autouse fixture of tests/conftest.py sets English back
    (row,) = rows_of_findings([error(Code.SHAPES_DIFFER, "shapes")])
    assert row.text == "Errore [certo]: shapes"


def _zeroed(message: str) -> FindingEvent:
    return FindingEvent(
        level="warning", code="precision_zeroed", reliability="certain", message=message
    )


def test_the_errors_of_a_job_come_after_its_findings_with_the_card_of_their_group() -> None:
    job = JobSnapshot(
        1,
        "job",
        ("merge",),
        JobStatus.FAILED,
        findings=(
            FindingEvent(
                level="warning", code="precision_zeroed", reliability="certain", message="z"
            ),
        ),
        errors=(ErrorEvent(group="not-anima", message="no"), ErrorEvent(group="new", message="?")),
    )
    assert rows_of_job(job) == (
        FindingRow("Warning [certo]: z", "checks.warning.precision-zeroed"),
        FindingRow("Error: no", "errors.error.not-anima"),
        FindingRow("Error: ?", None),  # a group this version does not know
    )


def test_an_error_read_in_the_app_gives_a_row_only_when_it_has_a_card() -> None:
    assert rows_of_error(NotAnimaModel("x"), "not Anima") == (
        FindingRow("Error: not Anima", "errors.error.not-anima"),
    )
    assert rows_of_error(ValueError("x"), "odd") == ()
