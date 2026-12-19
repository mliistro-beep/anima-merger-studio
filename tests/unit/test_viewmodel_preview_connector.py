"""The Preview page refuses a model with the Semantic Connector before Start, in every mode."""

from pathlib import Path

import pytest

from anima_merger.i18n import set_language
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.preview_blocks_form import BlocksForm
from anima_merger.viewmodel.preview_blocks_validation import validate_blocks
from anima_merger.viewmodel.preview_explore_form import ExploreForm
from anima_merger.viewmodel.preview_explore_validation import validate_explore
from anima_merger.viewmodel.preview_form import PreviewForm
from anima_merger.viewmodel.preview_grid_form import GridAxisRow, GridForm
from anima_merger.viewmodel.preview_grid_validation import validate_grid
from anima_merger.viewmodel.preview_merge import TemporaryMerge
from anima_merger.viewmodel.preview_validation import validate_form
from tests.unit import safety_helpers

REASON = "has the Semantic Connector (Anima-3.8B v1.1)"


@pytest.fixture
def plain(tmp_path: Path) -> str:
    return str(safety_helpers.checkpoint(tmp_path, 52, name="plain.safetensors").header.path)


@pytest.fixture
def v11(tmp_path: Path) -> str:
    made = safety_helpers.checkpoint(tmp_path, 52, name="v11.safetensors", connector=True)
    return str(made.header.path)


def refused(problems: tuple[FormProblem, ...]) -> list[str]:
    """The fields refused for the connector."""
    return [problem.field for problem in problems if REASON in problem.text]


def merge_of(*models: str) -> TemporaryMerge:
    return TemporaryMerge(models, "model_stock", None, block_count=52)


def test_the_checkpoint_field(plain: str, v11: str) -> None:
    assert validate_form(PreviewForm(checkpoint=plain, prompt="x"), 52, ()) == ()

    problems = validate_form(PreviewForm(checkpoint=v11, prompt="x"), 52, ())

    assert refused(problems) == ["checkpoint"]
    assert len(problems) == 1
    assert "ComfyUI or Forge" in problems[0].text


def test_the_blocks_mode(v11: str) -> None:
    base = PreviewForm(checkpoint=v11, prompt="x")

    assert refused(validate_blocks(base, BlocksForm(), 52, ())) == ["checkpoint"]


def test_a_temporary_merge_counts_only_for_model_a(plain: str, v11: str) -> None:
    def fields(*models: str) -> list[str]:
        return refused(validate_form(PreviewForm(prompt="x", merge=merge_of(*models)), None, ()))

    assert fields(v11, plain) == ["merge"]
    assert fields(plain, v11) == []


def test_each_checkpoint_of_a_grid_axis(plain: str, v11: str) -> None:
    base = PreviewForm(checkpoint=plain, prompt="x")
    grid = GridForm(x=GridAxisRow(name="model", models=(plain, v11)))

    problems = validate_grid(base, grid, 52, ())

    assert refused(problems) == ["axis-x"]
    assert "v11.safetensors" in problems[0].text


def test_explore_looks_at_its_first_checkpoint(plain: str, v11: str) -> None:
    def fields(*models: str) -> list[str]:
        return refused(validate_explore(PreviewForm(prompt="x"), ExploreForm(models=models), ()))

    assert fields(v11, plain) == ["explore-models"]
    assert fields(plain, v11) == []


def test_a_file_that_cannot_be_read_is_left_to_the_other_checks(tmp_path: Path) -> None:
    broken = tmp_path / "broken.safetensors"
    broken.write_bytes(b"x")

    assert validate_form(PreviewForm(checkpoint=str(broken), prompt="x"), 52, ()) == ()


def test_the_reason_is_said_in_italian(v11: str) -> None:
    set_language("it")  # the fixture of conftest puts English back

    problem = validate_form(PreviewForm(checkpoint=v11, prompt="x"), 52, ())[0]

    assert "ha il Semantic Connector (Anima-3.8B v1.1)" in problem.text
