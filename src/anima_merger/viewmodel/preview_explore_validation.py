"""What the Preview page checks in Explore mode before Check and Start, in plain words (no Qt).

The base is checked as in the Image mode (`preview_validation.validate_form`) without the
Checkpoint field and the temporary merge, which Explore does not use (it merges the checkpoints of
its own list), and without the image file; then the options of the merge and of the tries
(`preview_explore_form.explore_options`, the first problem), then each checkpoint of the list:
a `.safetensors` file that exists, the first one without the Semantic
Connector. Whether they can be merged together is left to Check.
"""

from collections.abc import Sequence
from dataclasses import replace

from anima_merger.i18n import t
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.model_summary import ModelPathError, check_model_path
from anima_merger.viewmodel.preview_connector import connector_problem
from anima_merger.viewmodel.preview_explore_form import ExploreForm, explore_options
from anima_merger.viewmodel.preview_form import InvalidPreviewForm, PreviewForm
from anima_merger.viewmodel.preview_validation import validate_form


def _model_problems(form: ExploreForm) -> list[FormProblem]:
    problems = []
    for index, path in enumerate(form.models):
        try:
            check_model_path(path)
            problem = connector_problem(path) if index == 0 else None  # of the merge: model A's
        except ModelPathError as exc:
            problem = str(exc)
        if problem is not None:
            text = t(
                "The checkpoint {path} cannot be used. {problem}",
                path=path,
                problem=problem,
            )
            problems.append(FormProblem("explore-models", text))
    return problems


def validate_explore(
    base: PreviewForm, form: ExploreForm, lora_counts: Sequence[int | None]
) -> tuple[FormProblem, ...]:
    """The problems of the exploration, in the order of the page; empty when it can be run."""
    own = replace(base, out="", merge=None)  # Explore merges its own list
    base_problems = validate_form(own, None, lora_counts, with_checkpoint=False)
    try:
        explore_options(form)
    except InvalidPreviewForm as problem:
        return (*base_problems, FormProblem(problem.field, str(problem)))
    return (*base_problems, *_model_problems(form))
