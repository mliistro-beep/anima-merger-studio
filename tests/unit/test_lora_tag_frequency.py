"""parse_tag_frequency: the strict, bounded reader of ss_tag_frequency (merge and analysis)."""

import json

import pytest

from anima_merger.core.lora_tag_frequency import (
    MAX_NAME_CHARS,
    MAX_TAG_CHARS,
    MAX_TAG_COUNT,
    MAX_TAG_ENTRIES,
    TAGS_KEY,
    parse_tag_frequency,
    read_tag_frequency,
)


def test_the_metadata_key_is_the_one_of_sd_scripts() -> None:
    assert TAGS_KEY == "ss_tag_frequency"


def test_a_valid_text_gives_the_counts_per_dataset() -> None:
    text = json.dumps({"10_acl": {"acl": 40, "1girl": 38}, "5_x": {"x": 1}})
    assert parse_tag_frequency(text) == {"10_acl": {"acl": 40, "1girl": 38}, "5_x": {"x": 1}}


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"a": []}',
        '{"a": {"t": "3"}}',
        '{"a": {"t": 1.5}}',
        '{"a": {"t": -1}}',
        '{"a": {"t": true}}',
        json.dumps({"a": {"t": MAX_TAG_COUNT + 1}}),
        "[" * 100000,
    ],
)
def test_text_that_does_not_fit_the_shape_gives_none(text: str) -> None:
    assert parse_tag_frequency(text) is None


def test_the_limits_of_size_and_entries_give_none() -> None:
    long_text = json.dumps({"set": {"t" * MAX_TAG_CHARS: 1}})
    many = json.dumps({"set": {str(n): 1 for n in range(MAX_TAG_ENTRIES + 1)}})
    assert parse_tag_frequency(long_text) is None
    assert parse_tag_frequency(many) is None


def test_the_limit_of_the_count_itself_is_accepted() -> None:
    assert parse_tag_frequency(json.dumps({"a": {"t": MAX_TAG_COUNT}})) == {
        "a": {"t": MAX_TAG_COUNT}
    }


def test_a_tag_or_a_dataset_name_over_the_limit_is_skipped_and_counted() -> None:
    long_tag, long_set = "t" * (MAX_NAME_CHARS + 1), "d" * (MAX_NAME_CHARS + 1)
    text = json.dumps(
        {"ok": {"a": 1, long_tag: 5, "b" * MAX_NAME_CHARS: 2}, long_set: {"x": 9, "y": 8}}
    )
    report = read_tag_frequency(text)
    assert report is not None
    assert report.counts == {"ok": {"a": 1, "b" * MAX_NAME_CHARS: 2}}
    assert report.skipped == 3  # one tag and the two tags of the long dataset name


def test_the_report_of_a_valid_text_has_nothing_skipped_and_none_for_a_bad_one() -> None:
    report = read_tag_frequency('{"a": {"t": 3}}')
    assert report is not None and report.counts == {"a": {"t": 3}} and report.skipped == 0
    assert read_tag_frequency("nope") is None


def test_the_plain_parser_keeps_long_names_because_the_merge_has_its_own_limits() -> None:
    text = json.dumps({"a": {"t" * (MAX_NAME_CHARS + 1): 1, "u": 2}})
    assert parse_tag_frequency(text) == {"a": {"t" * (MAX_NAME_CHARS + 1): 1, "u": 2}}
    report = read_tag_frequency(text, name_limit=None)
    assert report is not None and report.skipped == 0 and len(report.counts["a"]) == 2
