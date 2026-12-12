"""What the Preview page checks in Blocks mode before Check and Start, in plain words (no Qt).

The base is checked as in the Image mode (`preview_validation.validate_form`), without the image
file of that mode, which an analysis does not use; then the options of the analysis
(`preview_blocks_form.blocks_options`, the first problem). Whether the LoRA has weights in the
blocks asked for is left to Check, which reads it.
"""

from collections.abc import Sequence
from dataclasses import replace

from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.preview_blocks_form import BlocksForm, blocks_options
from anima_merger.viewmodel.preview_form import InvalidPreviewForm, PreviewForm
from anima_merger.viewmodel.preview_validation import validate_form


def validate_blocks(
    base: PreviewForm,
    form: BlocksForm,
    checkpoint_count: int | None,
    lora_counts: Sequence[int | None],
) -> tuple[FormProblem, ...]:
    """The problems of the analysis, in the order of the page; empty when it can be run."""
    base_problems = validate_form(replace(base, out=""), checkpoint_count, lora_counts)
    try:
        blocks_options(base, form)
    except InvalidPreviewForm as problem:
        return (*base_problems, FormProblem(problem.field, str(problem)))
    return base_problems
