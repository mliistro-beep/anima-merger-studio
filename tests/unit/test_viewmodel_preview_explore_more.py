"""Explore mode: its checks, its words, what is remembered and its folder."""

import json
from pathlib import Path

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.preview_explore_form import ExploreForm
from anima_merger.viewmodel.preview_explore_result import (
    cell_choices,
    explore_check_headline,
    explore_queued_text,
    explore_start_headline,
)
from anima_merger.viewmodel.preview_explore_validation import validate_explore
from anima_merger.viewmodel.preview_form import PreviewForm
from anima_merger.viewmodel.preview_grid_memory import (
    EXPLORE_MODE,
    explore_from_text,
    explore_to_text,
    mode_from_text,
)
from tests.unit.bake_helpers import make_checkpoint


def job(status: JobStatus, exit_code: int | None = 0) -> JobSnapshot:
    return JobSnapshot(1, "x", ("explore",), status, exit_code=exit_code)


def test_a_good_exploration_has_no_problem_and_needs_no_checkpoint(tmp_path: Path) -> None:
    a = make_checkpoint(tmp_path, "a.safetensors")
    b = make_checkpoint(tmp_path, "b.safetensors")
    base = PreviewForm(prompt="x", out="/x/taken.png")

    assert validate_explore(base, ExploreForm(models=(str(a), str(b))), ()) == ()


def test_a_checkpoint_of_the_list_that_is_not_there_is_named(tmp_path: Path) -> None:
    a = make_checkpoint(tmp_path, "a.safetensors")
    form = ExploreForm(models=(str(a), str(tmp_path / "gone.safetensors")))

    problems = validate_explore(PreviewForm(prompt="x"), form, ())

    assert [p.field for p in problems] == ["explore-models"]
    assert "gone.safetensors" in problems[0].text


def test_the_problems_of_the_base_come_first() -> None:
    problems = validate_explore(PreviewForm(), ExploreForm(), ())

    assert problems[0].field == "prompt" and problems[-1].field == "explore-models"


def test_each_image_is_offered_with_its_weight_seed() -> None:
    form = ExploreForm(models=("/m/a.safetensors", "/m/b.safetensors"), count="2", explore_seed="9")

    choices = cell_choices(form)

    assert len(choices) == 2 and choices[0][0].startswith("Image 1: wseed ")
    assert str(choices[1][1]) in choices[1][0]


@pytest.mark.parametrize(
    ("snapshot", "words"),
    [
        (job(JobStatus.FINISHED), "could be made"),
        (job(JobStatus.CANCELLED, None), "cancelled"),
        (job(JobStatus.FAILED, 1), "problems below"),
        (job(JobStatus.FAILED, 2), "could not run"),
    ],
)
def test_the_check_headline(snapshot: JobSnapshot, words: str) -> None:
    assert words in explore_check_headline(snapshot)


def test_the_start_headline(tmp_path: Path) -> None:
    sheet = tmp_path / "sheet.jpg"

    def headline(snapshot: JobSnapshot, sheets: tuple[Path, ...], resumable: bool) -> str:
        return explore_start_headline(snapshot, tmp_path, sheets, resumable=resumable)

    assert "Save this merge" in headline(job(JobStatus.FINISHED), (sheet,), False)
    assert "sheet" in headline(job(JobStatus.FINISHED), (), True)
    assert "Resume" in headline(job(JobStatus.CANCELLED, 130), (), True)
    assert "Resume" in headline(job(JobStatus.FAILED, 1), (), True)
    assert "Start" in headline(job(JobStatus.CANCELLED, 130), (), False)
    assert "Start" in headline(job(JobStatus.FAILED, 1), (), False)


def test_the_queued_texts() -> None:
    assert "few seconds" in explore_queued_text(check=True, cells=8)
    assert "8" in explore_queued_text(check=False, cells=8)


def test_the_explore_options_come_back_as_they_were() -> None:
    form = ExploreForm(
        models=("/m/a.safetensors", "/m/b.safetensors"),
        method="slerp",
        low="0.2",
        high="0.8",
        count="12",
        explore_seed="42",
        new_blocks="from_source",
    )

    assert explore_from_text(explore_to_text(form)) == form
    assert mode_from_text(EXPLORE_MODE) == EXPLORE_MODE


@pytest.mark.parametrize(
    "text",
    [None, "", "{", json.dumps({"version": 1, "models": "a"}), json.dumps({"version": 7})],
)
def test_explore_options_that_cannot_be_trusted_give_the_defaults(text: object) -> None:
    assert explore_from_text(text) == ExploreForm()


def test_explore_options_past_the_limits_are_not_saved() -> None:
    assert explore_to_text(ExploreForm(models=("/m/a.safetensors",) * 4)) is None
