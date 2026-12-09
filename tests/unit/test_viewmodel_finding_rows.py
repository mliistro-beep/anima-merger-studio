"""The rows of the list of findings a page shows (M4.10b4): a text and the card that explains it."""

from anima_merger.core.safety_types import Code, Reliability, error, warning
from anima_merger.i18n import set_language
from anima_merger.jobs.events import FindingEvent
from anima_merger.viewmodel.finding_rows import FindingRow, rows_of_events, rows_of_findings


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
