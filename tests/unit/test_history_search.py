"""Searching the History and finding one entry by its id."""

from pathlib import Path

import pytest

from anima_merger.history.search import (
    MIN_ID_CHARS,
    AmbiguousHistoryId,
    HistoryQuery,
    UnknownHistoryId,
    find_entry,
    search,
)
from tests.unit.history_helpers import entry

MERGE = entry(1)
FAILED_BAKE = entry(
    2,
    command="bake",
    args=("bake", "/c/base.safetensors", "--lora", "/l/ink.safetensors"),
    outcome="failed",
    exit_code=1,
    error="The LoRA does not fit this checkpoint",
    outputs=(),
    sources=({"path": Path("/l/ink.safetensors"), "sha256": "e" * 64},),
)
GRID = entry(3, command="grid", args=("grid",), outcome="cancelled", exit_code=130, outputs=())
ALL = (MERGE, FAILED_BAKE, GRID)


def test_without_filters_every_entry_comes_newest_first() -> None:
    assert search(ALL, HistoryQuery()) == (GRID, FAILED_BAKE, MERGE)


def test_the_limit_keeps_the_newest() -> None:
    assert search(ALL, HistoryQuery(), limit=2) == (GRID, FAILED_BAKE)


def test_a_limit_of_zero_means_all() -> None:
    assert len(search(ALL, HistoryQuery(), limit=0)) == 3


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (HistoryQuery(outcome="failed"), (FAILED_BAKE,)),
        (HistoryQuery(command="grid"), (GRID,)),
        (HistoryQuery(text="INK"), (FAILED_BAKE,)),  # a path, case ignored
        (HistoryQuery(text="does not fit"), (FAILED_BAKE,)),  # the error
        (HistoryQuery(text="e" * 64), (FAILED_BAKE,)),  # a hash
        (HistoryQuery(text="out.safetensors"), (MERGE,)),  # a written file
        (HistoryQuery(text="bake"), (FAILED_BAKE,)),  # the command
        (HistoryQuery(text=MERGE.id[-6:]), (MERGE,)),  # the id
        (HistoryQuery(text="nothing like it"), ()),
        (HistoryQuery(text="merge", outcome="failed"), ()),
    ],
)
def test_filters_and_text_narrow_the_list(
    query: HistoryQuery, expected: tuple[object, ...]
) -> None:
    assert search(ALL, query) == expected


def test_spaces_around_the_text_are_ignored() -> None:
    assert search(ALL, HistoryQuery(text="  bake ")) == (FAILED_BAKE,)


def test_an_entry_is_found_by_its_full_id_or_a_unique_start() -> None:
    assert find_entry(ALL, GRID.id) == GRID
    unique = entry(4, id="ab" + "0" * 30)
    assert find_entry((*ALL, unique), "AB00") == unique  # case ignored


def test_an_unknown_id_says_where_to_find_the_ids() -> None:
    with pytest.raises(UnknownHistoryId, match="anima-merger history list"):
        find_entry(ALL, "ffff")


def test_a_start_shared_by_two_entries_asks_for_more_characters() -> None:
    twins = (entry(4, id="abcd" + "1" * 28), entry(5, id="abcd" + "2" * 28))
    with pytest.raises(AmbiguousHistoryId, match="more characters"):
        find_entry((*ALL, *twins), "abcd")


def test_a_start_too_short_is_refused() -> None:
    with pytest.raises(UnknownHistoryId, match=str(MIN_ID_CHARS)):
        find_entry(ALL, "0" * (MIN_ID_CHARS - 1))


def test_an_id_that_is_not_hex_is_refused() -> None:
    with pytest.raises(UnknownHistoryId):
        find_entry(ALL, "zzzz")


def test_the_origin_keeps_the_entries_added_or_those_that_ran() -> None:
    ran, added = entry(1), entry(2, origin="added", args=("merge",))

    assert search((ran, added), HistoryQuery(origin="added")) == (added,)
    assert search((ran, added), HistoryQuery(origin="run")) == (ran,)
    assert search((ran, added), HistoryQuery()) == (added, ran)
