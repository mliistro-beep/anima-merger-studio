"""What the Preview page checks in Grid mode before Check and Start, in plain words (no Qt).

The base of the grid is checked as in the Image mode (`preview_validation.validate_form`),
without the image file of that mode, which a grid does not use. Then the axes
(`preview_grid_form.axis_options`, the first problem) and the files of a model axis: each must
be a `.safetensors` file that exists, without the Semantic Connector. Whether those
checkpoints fit the LoRAs is left to Check, which reads them.
"""

from collections.abc import Sequence
from dataclasses import replace

from anima_merger.i18n import t
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.model_summary import ModelPathError, check_model_path
from anima_merger.viewmodel.preview_connector import connector_problem
from anima_merger.viewmodel.preview_form import InvalidPreviewForm, PreviewForm
from anima_merger.viewmodel.preview_grid_form import GridForm, axis_options
from anima_merger.viewmodel.preview_validation import validate_form


def _axis_problems(base: PreviewForm, grid: GridForm) -> list[FormProblem]:
    try:
        axis_options(base, grid)
    except InvalidPreviewForm as problem:
        return [FormProblem(problem.field, str(problem))]
    return []


def _model_problems(grid: GridForm) -> list[FormProblem]:
    problems = []
    for flag, row in grid.rows():
        if row.name != "model":
            continue
        for path in row.models:
            try:
                check_model_path(path)
                problem = connector_problem(path)
            except ModelPathError as exc:
                problem = str(exc)
            if problem is not None:
                text = t(
                    "{axis}: the checkpoint {path} cannot be used. {problem}",
                    axis=flag.upper(),
                    path=path,
                    problem=problem,
                )
                problems.append(FormProblem(f"axis-{flag}", text))
    return problems


def validate_grid(
    base: PreviewForm,
    grid: GridForm,
    checkpoint_count: int | None,
    lora_counts: Sequence[int | None],
) -> tuple[FormProblem, ...]:
    """The problems of the grid, in the order of the page; empty when it can be run."""
    base_problems = validate_form(replace(base, out=""), checkpoint_count, lora_counts)
    axis_problems = _axis_problems(base, grid)
    model_problems = _model_problems(grid) if not axis_problems else []
    return (*base_problems, *axis_problems, *model_problems)
