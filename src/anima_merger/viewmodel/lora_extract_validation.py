"""What the Extract LoRA page checks before it runs anything, in plain words (no Qt).

`validate_form` returns the problems of a form, each with the field it belongs to and a message
that says what is wrong and what to do, in the order of the page. It reads the file system only to
look (the checkpoints exist; the output is a new `.safetensors` and the table a new `.csv`, each
in an existing folder: the same checks `extract --check` runs). The block counts come from the
headers read by the two checkpoint fields, which already refuse a LoRA; a file whose count is not
known (still being read, or not usable) is a problem of its own.

What is checked is what the command refuses for the options of the form:

- the same file as base and tuned (their difference is zero);
- two checkpoints of different generations (a LoRA holds the difference of the same layers);
- a rank, a rank method the extraction cannot use, and the number of the method;
- the format and the precision; the output, and the table (a new `.csv`, not the output).

What needs more than the headers (shapes of every tensor, the energy kept) is left to the command.
"""

import os
from pathlib import Path

from anima_merger.core.analyze_export import check_csv_destination
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.i18n import t
from anima_merger.viewmodel.form_checks import FormProblem, capital, file_problems, output_problems
from anima_merger.viewmodel.lora_extract_form import (
    KEEP_PRECISION,
    LORA_FORMATS,
    PRECISIONS,
    InvalidLoraExtractForm,
    LoraExtractForm,
    check_choice,
    rank_options,
)


def _base_problems(form: LoraExtractForm, count: int | None) -> list[FormProblem]:
    text = form.base.strip()
    if not text:
        return [FormProblem("base", t("Choose the base checkpoint: the model you start from."))]
    return file_problems(
        "base",
        text,
        count,
        unusable=lambda problem: t("Base checkpoint: {problem}", problem=problem),
        not_ready=t(
            "The base checkpoint cannot be used yet. If its file is still being read, wait a "
            "moment; otherwise read the message under the field and choose another file."
        ),
    )


def _tuned_problems(form: LoraExtractForm, count: int | None) -> list[FormProblem]:
    text = form.tuned.strip()
    if not text:
        return [
            FormProblem(
                "tuned",
                t("Choose the tuned checkpoint: the model trained or merged from the base."),
            )
        ]
    return file_problems(
        "tuned",
        text,
        count,
        unusable=lambda problem: t("Tuned checkpoint: {problem}", problem=problem),
        not_ready=t(
            "The tuned checkpoint cannot be used yet. If its file is still being read, wait a "
            "moment; otherwise read the message under the field and choose another file."
        ),
    )


def _same_file(base: str, tuned: str) -> bool:
    try:
        return os.path.samefile(base, tuned)
    except OSError:  # a file that cannot be read is told by its own field
        return os.path.abspath(base) == os.path.abspath(tuned)


def _pair_problems(
    form: LoraExtractForm, base_count: int | None, tuned_count: int | None
) -> list[FormProblem]:
    """The two checkpoints together: the same file, or two generations."""
    base, tuned = form.base.strip(), form.tuned.strip()
    if not base or not tuned:
        return []
    if _same_file(base, tuned):
        return [
            FormProblem(
                "tuned",
                t(
                    "The base and the tuned checkpoint are the same file, so their difference "
                    "is zero and there is nothing to extract. Choose the trained model as the "
                    "tuned checkpoint."
                ),
            )
        ]
    if base_count is None or tuned_count is None or base_count == tuned_count:
        return []
    return [
        FormProblem(
            "tuned",
            t(
                "The tuned checkpoint has {tuned} blocks and the base checkpoint {base}: a LoRA "
                "holds the difference between the same layers, and two generations do not have "
                "the same layers. Choose two checkpoints of the same generation.",
                tuned=tuned_count,
                base=base_count,
            ),
        )
    ]


def _rank_problems(form: LoraExtractForm) -> list[FormProblem]:
    """The rank, the rank method and its number (one problem: each needs the one before)."""
    try:
        rank_options(form)
    except InvalidLoraExtractForm as problem:
        return [FormProblem(problem.field, str(problem))]
    return []


def _choice_problems(form: LoraExtractForm) -> list[FormProblem]:
    """The format and the precision, each on its own."""
    found: list[FormProblem] = []
    for value, choices, field in (
        (form.file_format, LORA_FORMATS, "format"),
        (form.precision, (KEEP_PRECISION, *PRECISIONS), "precision"),
    ):
        try:
            check_choice(value, choices, field)
        except InvalidLoraExtractForm as problem:
            found.append(FormProblem(problem.field, str(problem)))
    return found


def _csv_problems(form: LoraExtractForm) -> list[FormProblem]:
    """The table is optional: a new `.csv` in an existing folder, and not the output."""
    text = form.csv.strip()
    if not text:
        return []
    if form.out.strip() and os.path.abspath(text) == os.path.abspath(form.out.strip()):
        return [
            FormProblem(
                "csv",
                t(
                    "The table file must not be the output LoRA file. Choose another name for "
                    "the table, ending in .csv, in the field Table file (CSV) (in Advanced mode)."
                ),
            )
        ]
    try:
        check_csv_destination(text)
    except SafeWriteError as problem:
        return [
            FormProblem(
                "csv",
                t(
                    "The table file cannot be used (field Table file (CSV), in Advanced mode). "
                    "{problem}",
                    problem=capital(str(problem)),
                ),
            )
        ]
    return []


def validate_form(
    form: LoraExtractForm, base_count: int | None, tuned_count: int | None
) -> tuple[FormProblem, ...]:
    """The problems of `form`, in the order of the page; empty when it can be run. The counts
    are the blocks of each checkpoint (None: not known yet, or not a usable checkpoint)."""
    sources = [Path(text.strip()) for text in (form.base, form.tuned) if text.strip()]
    return (
        *_base_problems(form, base_count),
        *_tuned_problems(form, tuned_count),
        *_pair_problems(form, base_count, tuned_count),
        *_rank_problems(form),
        *_choice_problems(form),
        *_csv_problems(form),
        *output_problems(form.out, sources),
    )
