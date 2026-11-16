"""The scores of the cells of `blocks`: pure arithmetic on pixels, with no Pillow."""

import pytest

from anima_merger.preview.blocks_scores import (
    CHANGED_THRESHOLD,
    CSV_HEADER,
    DIFF_GAIN,
    OFF_MIN_MEAN_DIFF,
    CellScore,
    RgbImage,
    ScoreError,
    analyse_cells,
    captions,
    compare,
    csv_text,
    diff_file_name,
    ranked,
    share_of_effect,
)
from anima_merger.preview.grid_sheet_job import BlocksCell, BlocksSpec


def image(*pixels: tuple[int, int, int], width: int | None = None) -> RgbImage:
    data = bytes(channel for pixel in pixels for channel in pixel)
    return RgbImage(width or len(pixels), len(pixels) // (width or len(pixels)), data)


def test_the_mean_difference_is_the_mean_of_the_channel_differences() -> None:
    a = image((0, 0, 0), (10, 20, 30))
    b = image((3, 0, 0), (10, 20, 24))

    result = compare(a, b)

    assert result.mean_diff == pytest.approx((3 + 6) / 6)


def test_the_difference_is_the_same_both_ways() -> None:
    a = image((200, 5, 9), (0, 0, 0))
    b = image((10, 50, 9), (7, 7, 7))

    assert compare(a, b).mean_diff == compare(b, a).mean_diff
    assert compare(a, b).difference == compare(b, a).difference


def test_identical_images_have_no_difference_at_all() -> None:
    a = image((1, 2, 3), (4, 5, 6))

    result = compare(a, a)

    assert result.mean_diff == 0 and result.changed_pct == 0
    assert result.difference == bytes(2)


def test_a_pixel_is_changed_when_a_channel_differs_by_more_than_the_threshold() -> None:
    a = image((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0))
    b = image(
        (CHANGED_THRESHOLD, 0, 0),  # at the threshold: not changed
        (0, CHANGED_THRESHOLD + 1, 0),  # above it in one channel: changed
        (0, 0, 255),
        (1, 1, 1),
    )

    assert compare(a, b).changed_pct == pytest.approx(50.0)


def test_the_difference_image_is_the_amplified_largest_channel_difference_up_to_255() -> None:
    a = image((0, 0, 0), (0, 0, 0), (0, 0, 0), (100, 100, 100))
    b = image((1, 0, 0), (0, 5, 2), (0, 0, 200), (100, 100, 100))

    assert compare(a, b).difference == bytes([DIFF_GAIN, 5 * DIFF_GAIN, 255, 0])


def test_images_of_another_size_cannot_be_compared() -> None:
    with pytest.raises(ScoreError, match="same size"):
        compare(
            image((0, 0, 0), (0, 0, 0)), image((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), width=2)
        )


@pytest.mark.parametrize("size", [(0, 1, b""), (2, 1, b"123"), (1, 1, b"1234")])
def test_pixels_that_do_not_fill_the_size_are_refused(size: tuple[int, int, bytes]) -> None:
    with pytest.raises(ScoreError, match="pixels"):
        RgbImage(*size)


def test_a_large_image_is_scored() -> None:
    side = 256
    a = RgbImage(side, side, bytes(side * side * 3))
    b = RgbImage(side, side, bytes([20]) * (side * side * 3))

    result = compare(a, b)

    assert (
        result.mean_diff == 20
        and result.changed_pct == 100
        and len(result.difference) == side * side
    )


def test_the_share_is_the_difference_over_the_difference_of_the_lora_off() -> None:
    assert share_of_effect(5.0, 10.0) == 0.5
    assert share_of_effect(15.0, 10.0) == 1.5  # a value above 1 can make more than the LoRA does
    assert share_of_effect(0.0, 10.0) == 0.0


def test_the_share_is_unknown_when_the_lora_off_is_the_reference() -> None:
    assert share_of_effect(0.0, 0.0) is None
    assert share_of_effect(3.0, 0.0) is None


def test_the_share_is_unknown_when_the_lora_off_barely_differs_from_the_reference() -> None:
    just_below = OFF_MIN_MEAN_DIFF * 0.99

    assert share_of_effect(0.04, just_below) is None
    assert share_of_effect(OFF_MIN_MEAN_DIFF, OFF_MIN_MEAN_DIFF) == 1.0  # the floor itself counts


def spec(groups: int = 2) -> BlocksSpec:
    def cell(number: int, role: str, label: str, blocks: str = "", value: str = "") -> BlocksCell:
        return BlocksCell.model_validate(
            {
                "file": f"cell_{number:02d}.png",
                "role": role,
                "label": label,
                "blocks": blocks,
                "value": value,
            }
        )

    return BlocksSpec(
        cells=(
            cell(1, "ref", "ref"),
            *(
                cell(n + 1, "group", f"blocks {n}-{n} @0", f"{n}-{n}", "0")
                for n in range(1, groups + 1)
            ),
            cell(groups + 2, "off", "off"),
        )
    )


def run(images: dict[str, RgbImage]) -> tuple[tuple[CellScore, ...], dict[str, bytes]]:
    saved: dict[str, bytes] = {}
    scores = analyse_cells(
        spec(), images.__getitem__, lambda name, _size, gray: saved.__setitem__(name, gray)
    )
    return scores, saved


def three_pixel_run() -> dict[str, RgbImage]:
    return {
        "cell_01.png": image((100, 100, 100)),
        "cell_02.png": image((110, 100, 100)),  # a tenth of the way: mean 10 / 3
        "cell_03.png": image((100, 100, 130)),  # a third of the way
        "cell_04.png": image((100, 130, 130)),  # the LoRA off
    }


def test_every_cell_is_scored_against_the_reference_and_the_share_against_the_lora_off() -> None:
    scores, _saved = run(three_pixel_run())

    assert [s.file for s in scores] == ["cell_01.png", "cell_02.png", "cell_03.png", "cell_04.png"]
    assert [round(s.mean_diff, 4) for s in scores] == [0.0, 3.3333, 10.0, 20.0]
    assert [round(s.share or 0, 4) for s in scores] == [0.0, 0.1667, 0.5, 1.0]
    assert (
        scores[1].label == "blocks 1-1 @0" and scores[1].blocks == "1-1" and scores[1].value == "0"
    )


def test_a_difference_image_is_made_for_every_cell_but_the_reference() -> None:
    _scores, saved = run(three_pixel_run())

    assert sorted(saved) == ["diff_02.png", "diff_03.png", "diff_04.png"]
    assert saved["diff_02.png"] == bytes([10 * DIFF_GAIN])


def test_the_difference_image_is_told_its_size() -> None:
    sizes: list[tuple[int, int]] = []
    analyse_cells(spec(), three_pixel_run().__getitem__, lambda _n, size, _g: sizes.append(size))

    assert sizes == [(1, 1)] * 3


def test_the_shares_are_unknown_when_the_lora_off_is_the_reference() -> None:
    same = {name: image((9, 9, 9)) for name in three_pixel_run()}

    scores, _saved = run(same)

    assert [s.share for s in scores] == [None] * 4


def test_the_ranking_holds_the_groups_by_the_largest_share_first() -> None:
    scores, _saved = run(three_pixel_run())

    assert [s.file for s in ranked(scores)] == ["cell_03.png", "cell_02.png"]


def test_a_group_without_a_share_goes_last_in_the_ranking() -> None:
    scores, _saved = run({name: image((9, 9, 9)) for name in three_pixel_run()})

    assert [s.file for s in ranked(scores)] == ["cell_02.png", "cell_03.png"]


def test_the_csv_has_a_row_for_each_cell_and_the_numbers_rounded() -> None:
    scores, _saved = run(three_pixel_run())

    lines = csv_text(scores).splitlines()

    assert lines[0] == CSV_HEADER
    assert lines[1] == "1,ref,,,0.000,0.00,0.0000"
    assert lines[3] == "3,blocks 2-2 @0,2-2,0,10.000,100.00,0.5000"
    assert lines[4] == "4,off,,,20.000,100.00,1.0000"
    assert csv_text(scores).endswith("\n")


def test_the_csv_quotes_a_blocks_list_with_commas_and_leaves_an_unknown_share_empty() -> None:
    score = CellScore("cell_05.png", "blocks 1,3 @0", "1,3", "0", 1.5, 2.0, None)

    assert csv_text((score,)).splitlines()[1] == '5,"blocks 1,3 @0","1,3",0,1.500,2.00,'


def test_the_captions_say_the_difference_the_changed_pixels_and_the_share() -> None:
    score = CellScore("cell_02.png", "blocks 1-1 @0", "1-1", "0", 12.34, 8.06, 0.456)

    assert captions(score) == ("diff 12.3, 8.1% changed", "share 46%")


def test_the_caption_of_an_unknown_share_says_so_and_the_reference_is_named() -> None:
    unknown = CellScore("cell_02.png", "x", "1-1", "0", 0.0, 0.0, None)
    reference = CellScore("cell_01.png", "ref", "", "", 0.0, 0.0, 0.0)

    assert captions(unknown)[1] == "share not known"
    assert captions(reference, is_reference=True) == ("reference",)


def test_the_name_of_a_difference_image_follows_its_cell() -> None:
    assert diff_file_name("cell_07.png") == "diff_07.png"
    assert diff_file_name("cell_123.png") == "diff_123.png"
