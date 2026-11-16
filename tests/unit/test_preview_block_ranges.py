"""The blocks of `blocks`: the list a user writes, the groups made of the blocks a LoRA touches,
and how a set of blocks is written back."""

import pytest

from anima_merger.preview.block_ranges import (
    BlockItem,
    BlockListError,
    parse_block_list,
    runs_text,
    split_groups,
)


def test_a_list_is_made_of_blocks_and_ranges_each_one_item() -> None:
    items = parse_block_list("0-10,18-27, 12 ")

    assert [(i.first, i.last) for i in items] == [(0, 10), (18, 27), (12, 12)]
    assert [i.text for i in items] == ["0-10", "18-27", "12"]
    assert list(items[2].blocks) == [12] and list(items[0].blocks) == list(range(11))


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "empty"),
        ("1,,2", "empty"),
        ("1,", "empty"),
        ("a", "'a'"),
        ("-3", "'-3'"),
        ("1-", "'1-'"),
        ("1-2-3", "'1-2-3'"),
        ("5-2", "'5-2'.*before"),
        ("1,1", "twice"),
        ("3-4,3-4", "twice"),
        ("1234", "'1234'"),
        ("٣", "'٣'"),
    ],
)
def test_a_list_that_is_not_written_as_blocks_is_refused_with_what_to_write(
    text: str, match: str
) -> None:
    with pytest.raises(BlockListError, match=match) as raised:
        parse_block_list(text)
    assert str(raised.value).startswith("--blocks")


def test_overlapping_items_are_allowed_as_they_are_different_cells() -> None:
    assert [i.text for i in parse_block_list("0-5,3-8")] == ["0-5", "3-8"]


def test_the_blocks_are_split_into_contiguous_groups_as_even_as_possible() -> None:
    groups = split_groups(list(range(28)), 4)
    assert [(g[0], g[-1], len(g)) for g in groups] == [
        (0, 6, 7),
        (7, 13, 7),
        (14, 20, 7),
        (21, 27, 7),
    ]

    groups = split_groups(list(range(10)), 4)  # the first groups take the extra blocks
    assert [len(g) for g in groups] == [3, 3, 2, 2]
    assert [b for g in groups for b in g] == list(range(10))


def test_the_groups_follow_the_blocks_the_lora_touches_even_with_gaps() -> None:
    groups = split_groups([2, 3, 4, 9, 10, 11], 2)

    assert groups == ((2, 3, 4), (9, 10, 11))
    assert split_groups([5], 1) == ((5,),)


def test_more_groups_than_blocks_is_refused_naming_the_most_it_can_make() -> None:
    with pytest.raises(BlockListError, match=r"3 blocks.*at most 3"):
        split_groups([1, 2, 3], 4)
    with pytest.raises(BlockListError, match="1 or more"):
        split_groups([1, 2, 3], 0)
    with pytest.raises(BlockListError, match="no weights in any block"):
        split_groups([], 1)


def test_a_set_of_blocks_is_written_as_runs() -> None:
    assert runs_text([0, 1, 2, 3, 4, 5, 6]) == "0-6"
    assert runs_text([5]) == "5"
    assert runs_text([0, 1, 2, 3, 5, 6]) == "0-3,5-6"
    assert runs_text([1, 3, 5]) == "1,3,5"
    assert BlockItem(4, 4).text == "4"


def test_the_count_of_items_is_checked_before_any_is_read() -> None:
    from anima_merger.preview.grid_axes import MAX_CELLS

    many = ",".join(["x"] * (MAX_CELLS - 1))  # not blocks: the count must be what is refused

    with pytest.raises(BlockListError, match=rf"{MAX_CELLS + 1} cells.*limit is {MAX_CELLS}"):
        parse_block_list(many)
    assert len(parse_block_list(",".join(str(n) for n in range(MAX_CELLS - 2)))) == MAX_CELLS - 2


def test_a_long_list_with_a_repeat_is_found_without_comparing_every_pair() -> None:
    items = [str(n) for n in range(90)]

    with pytest.raises(BlockListError, match="89 twice"):
        parse_block_list(",".join([*items, "89"]))


def test_a_value_is_written_with_its_full_precision() -> None:
    from anima_merger.preview.block_ranges import value_text

    assert [value_text(v) for v in (0.0, -0.0, 0.5, -10.0, 3.0)] == ["0", "0", "0.5", "-10", "3"]
    assert value_text(0.1234567) == "0.1234567"
    assert value_text(0.1234567) != value_text(0.1234568)
    assert float(value_text(1e-7)) == 1e-7
