"""The help of `explore` explains the dice, the seeds, the cost and how to keep a result."""

import pytest

from anima_merger.cli import main
from anima_merger.preview.explore_seeds import SEED_LIMIT
from anima_merger.preview.grid_estimate import LOAD_SECONDS, MERGE_LOAD_SECONDS


@pytest.fixture
def text(capsys: pytest.CaptureFixture[str]) -> str:
    assert main(["explore", "--help"]) == 0
    return " ".join(capsys.readouterr().out.split())


def test_what_it_is_for_and_that_nothing_is_saved(text: str) -> None:
    assert "Roll the dice" in text and "--count, default 8" in text
    assert "Nothing is saved until you run that line" in text
    assert "same prompt and the same image seed" in text


def test_the_derivation_of_the_seeds_is_written_as_the_code_does_it(text: str) -> None:
    assert "random.Random(S)" in text and f"randrange({SEED_LIMIT})" in text
    assert "never the global generator" in text and "skipping a value already drawn" in text
    assert "keeps the first ones" in text and "--explore-seed S" in text


def test_the_cost_per_cell_is_the_one_of_the_estimate(text: str) -> None:
    assert f"about {MERGE_LOAD_SECONDS} s for the merge and {LOAD_SECONDS} s for the load" in text
    assert "RTX 3060" in text and "At most 100 cells" in text


def test_how_to_keep_a_result_and_the_file_of_commands(text: str) -> None:
    assert "'anima-merger merge ...' line that saves its merge" in text
    assert "--random-seed N --low X --high X" in text and "explore.txt" in text
    assert "quoted" in text


def test_the_options_that_fix_the_weights_are_said_to_be_refused(text: str) -> None:
    assert "--weights, --preset and --random-seed are not accepted" in text


def test_every_claim_has_its_reliability_label_and_the_exit_codes_are_there(text: str) -> None:
    assert text.count("certo") >= 3 and text.count("probabile") >= 3
    assert "da verificare su Anima" in text
    assert "130" in text and "fewer than two models" in text


def test_a_folder_is_resumed_only_by_the_same_seed_and_count_and_cannot_be_extended(
    text: str,
) -> None:
    assert "same --explore-seed and the same --count" in text
    assert "cannot be extended" in text and "new --out" in text
