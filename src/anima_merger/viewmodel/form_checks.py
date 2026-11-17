"""The checks that every operation form makes the same way (no Qt): a model file, the output file
and the precision. Each returns the problems as `FormProblem` values with a message that says what
is wrong and what to do.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import short_text
from anima_merger.core.output_destination import check_output_destination
from anima_merger.viewmodel.merge_form import KEEP_PRECISION, PRECISIONS
from anima_merger.viewmodel.model_summary import ModelPathError, check_model_path


@dataclass(frozen=True)
class FormProblem:
    field: str  # `model_a`, `out`, `weights`...: what the message is about
    text: str


def capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def file_problems(field: str, name: str, text: str, count: int | None) -> list[FormProblem]:
    """The problems of the model file at `text` that `name` ("Model A", "LoRA 2") stands for:
    not a usable path, or a file whose block count (`count`) is not known yet."""
    try:
        check_model_path(text)
    except ModelPathError as problem:
        return [FormProblem(field, f"{name}: {problem}")]
    if count is None:
        return [
            FormProblem(
                field,
                f"{name} cannot be used yet. If its file is still being read, wait a "
                "moment; otherwise read the message under the field and choose another file.",
            )
        ]
    return []


def output_problems(out: str, sources: Sequence[Path]) -> list[FormProblem]:
    """The problems of the output file: none chosen, or refused by the destination check (the
    same one `--check` runs)."""
    text = out.strip()
    if not text:
        return [FormProblem("out", "Choose where to save the result: a new .safetensors file.")]
    try:
        check_output_destination(sources, text)
    except SafeWriteError as problem:
        return [FormProblem("out", f"The output file cannot be used. {capital(str(problem))}")]
    return []


def precision_problems(precision: str) -> list[FormProblem]:
    if precision in (KEEP_PRECISION, *PRECISIONS):
        return []
    return [
        FormProblem(
            "precision", f"{short_text(precision)} is not a precision. Choose one from the list."
        )
    ]
