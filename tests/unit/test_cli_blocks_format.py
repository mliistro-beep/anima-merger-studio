"""What `blocks` says after the run: where the files are and the ranking of the groups."""

from collections.abc import Mapping

from anima_merger.cli_blocks_format import blocks_result_lines
from anima_merger.preview.blocks_scores import OFF_MIN_MEAN_DIFF
from anima_merger.preview.grid_sheet_job import BlocksCell, BlocksSpec
from anima_merger.preview.run_process import ScoreLine


def spec(groups: int = 3) -> BlocksSpec:
    def cell(number: int, role: str, label: str) -> BlocksCell:
        return BlocksCell.model_validate(
            {
                "file": f"cell_{number:02d}.png",
                "role": role,
                "label": label,
                "blocks": "" if role != "group" else "0-1",
                "value": "" if role != "group" else "0",
            }
        )

    return BlocksSpec(
        cells=(
            cell(1, "ref", "ref"),
            *(cell(n + 1, "group", f"blocks {n} @0") for n in range(1, groups + 1)),
            cell(groups + 2, "off", "off"),
        )
    )


def lines_of(shares: Mapping[int, float | None], groups: int = 3) -> list[ScoreLine]:
    return [
        ScoreLine(f"cell_{n:02d}.png", 10.0 * (share or 0.0), 25.0, share)
        for n, share in shares.items()
        if n <= groups + 2
    ]


FULL = {1: 0.0, 2: 0.2, 3: 0.9, 4: 0.55, 5: 1.0}


def test_the_files_are_named_and_the_groups_are_ranked_by_share() -> None:
    lines = blocks_result_lines(
        spec(), ["/g/diff_02.png", "/g/diff_03.png"], ["/g/blocks.csv"], lines_of(FULL)
    )

    assert lines[0].startswith("Difference images written: 2 in /g")
    assert lines[1] == "Scores written: /g/blocks.csv"
    ranking = [line for line in lines if line.lstrip().startswith(("1.", "2.", "3."))]
    assert [line.split()[1:3] for line in ranking] == [
        ["blocks", "2"],
        ["blocks", "3"],
        ["blocks", "1"],
    ]
    assert (
        "share  90%" in ranking[0]
        and "mean diff 9.0" in ranking[0]
        and "changed 25.0%" in ranking[0]
    )


def test_the_reference_and_the_lora_off_are_not_in_the_ranking() -> None:
    lines = blocks_result_lines(spec(), [], [], lines_of(FULL))

    ranking = [line for line in lines if line.startswith("  ")]
    assert len(ranking) == 3 and not any(" ref " in line or " off " in line for line in ranking)


def test_the_ranking_is_labelled_probabile_and_has_a_reading_hint() -> None:
    text = "\n".join(
        blocks_result_lines(spec(), ["/g/diff_02.png"], ["/g/blocks.csv"], lines_of(FULL))
    )

    assert "probabile" in text and "another --seed" in text and "diff_NN.png" in text
    assert "reference" in text and "LoRA off" in text


def test_a_group_whose_share_is_not_known_is_listed_last() -> None:
    shares = {1: 0.0, 2: None, 3: 0.4, 4: 0.1, 5: 1.0}

    lines = blocks_result_lines(spec(), [], [], lines_of(shares))

    ranking = [line for line in lines if line.startswith("  ")]
    assert [line.split()[2] for line in ranking] == ["2", "3", "1"]
    assert "share n/a" in ranking[-1] and "share  40%" in ranking[0]


def test_when_the_lora_off_barely_differs_there_is_no_ranking_and_the_user_is_told_why() -> None:
    shares = {1: None, 2: None, 3: None, 4: None, 5: None}

    lines = blocks_result_lines(spec(), [], [], lines_of(shares))

    text = "\n".join(lines)
    assert "barely differs from the reference" in text and f"below {OFF_MIN_MEAN_DIFF:g}" in text
    assert "--strength" in text and "another prompt" in text and "another --seed" in text
    assert "1." not in text and "same image" not in text


def test_without_the_scores_of_every_cell_the_user_is_sent_to_the_table() -> None:
    lines = blocks_result_lines(spec(), [], ["/g/blocks.csv"], lines_of(FULL)[:-2])

    text = "\n".join(lines)
    assert "no ranking" in text and "blocks.csv" in text and "1." not in text


def test_a_name_that_could_deceive_the_terminal_is_shown_safely() -> None:
    lines = blocks_result_lines(
        spec(), ["/g/\x1b[31mx/diff_02.png"], ["/g/\x1b[2Jblocks.csv"], lines_of(FULL)
    )

    assert not any("\x1b" in line for line in lines)
