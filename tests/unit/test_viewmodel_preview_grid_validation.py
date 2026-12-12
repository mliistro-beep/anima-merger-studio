"""What the Preview page checks in Grid mode before Check and Start."""

from pathlib import Path

from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.preview_form import PreviewForm
from anima_merger.viewmodel.preview_grid_form import GridAxisRow, GridForm
from anima_merger.viewmodel.preview_grid_validation import validate_grid
from tests.unit.bake_helpers import make_checkpoint


def base(checkpoint: Path, out: str = "") -> PreviewForm:
    return PreviewForm(checkpoint=str(checkpoint), prompt="a red dress", out=out)


def fields(problems: tuple[FormProblem, ...]) -> list[str]:
    return [problem.field for problem in problems]


def test_a_good_grid_has_no_problem(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path, "base.safetensors")

    assert validate_grid(base(checkpoint), GridForm(GridAxisRow("seed", "1,2")), 28, ()) == ()


def test_the_image_file_of_the_image_mode_is_not_a_problem_of_a_grid(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path, "base.safetensors")
    taken = tmp_path / "taken.png"
    taken.write_bytes(b"x")

    form = base(checkpoint, out=str(taken))

    assert validate_grid(form, GridForm(GridAxisRow("seed", "1")), 28, ()) == ()


def test_the_problems_of_the_base_come_before_those_of_the_axes(tmp_path: Path) -> None:
    problems = validate_grid(PreviewForm(), GridForm(GridAxisRow()), None, ())

    assert fields(problems)[0] == "checkpoint" and fields(problems)[-1] == "axis-x"


def test_a_model_of_the_axis_that_is_not_there_is_named(tmp_path: Path) -> None:
    checkpoint = make_checkpoint(tmp_path, "base.safetensors")
    other = make_checkpoint(tmp_path, "other.safetensors")
    grid = GridForm(GridAxisRow("model", models=(str(other), str(tmp_path / "gone.safetensors"))))

    problems = validate_grid(base(checkpoint), grid, 28, ())

    assert fields(problems) == ["axis-x"]
    assert "gone.safetensors" in problems[0].text
