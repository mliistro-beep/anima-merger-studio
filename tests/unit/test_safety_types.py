"""Finding, SafetyReport and the error raised for a report with errors."""

import dataclasses

import pytest

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.safety import (
    Code,
    Finding,
    Level,
    Reliability,
    SafetyCheckFailed,
    SafetyReport,
)


def finding(level: Level, message: str = "m", code: Code = Code.TURBO) -> Finding:
    return Finding(level, code, message, Reliability.CERTAIN)


def test_the_levels_and_reliabilities_are_stable_strings() -> None:
    assert [str(level) for level in Level] == ["error", "warning"]
    assert [str(r) for r in Reliability] == ["certain", "probable", "to_verify"]


def test_the_codes_are_unique_stable_lowercase_strings() -> None:
    values = [str(code) for code in Code]
    assert len(set(values)) == len(values)
    assert all(value == value.lower() and " " not in value for value in values)


def test_a_finding_is_frozen() -> None:
    item = finding(Level.ERROR)
    with pytest.raises(dataclasses.FrozenInstanceError):
        item.message = "x"  # type: ignore[misc]


def test_the_report_splits_errors_and_warnings_in_order() -> None:
    first, second, third = (
        finding(Level.ERROR, "a"),
        finding(Level.WARNING, "b"),
        finding(Level.ERROR, "c"),
    )
    report = SafetyReport((first, second, third))
    assert report.errors == (first, third)
    assert report.warnings == (second,)
    assert report.has_errors


def test_an_empty_report_has_nothing_and_does_not_raise() -> None:
    report = SafetyReport()
    assert report.findings == ()
    assert not report.has_errors
    report.raise_if_errors()


def test_warnings_alone_do_not_raise() -> None:
    SafetyReport((finding(Level.WARNING),)).raise_if_errors()


def test_errors_raise_with_all_the_error_messages_and_not_the_warnings() -> None:
    report = SafetyReport(
        (
            finding(Level.ERROR, "first problem"),
            finding(Level.WARNING, "only a warning"),
            finding(Level.ERROR, "second problem"),
        )
    )
    with pytest.raises(SafetyCheckFailed) as info:
        report.raise_if_errors()
    text = str(info.value)
    assert "first problem" in text and "second problem" in text
    assert "only a warning" not in text
    assert info.value.messages == ("first problem", "second problem")
    assert isinstance(info.value, AnimaMergerError)


def test_reports_combine_in_order() -> None:
    one = SafetyReport((finding(Level.WARNING, "a"),))
    two = SafetyReport((finding(Level.ERROR, "b"),))
    assert [f.message for f in SafetyReport.combine(one, two).findings] == ["a", "b"]
    assert SafetyReport.combine().findings == ()
