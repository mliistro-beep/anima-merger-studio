"""What the Convert page checks before it runs anything, in plain words (no Qt).

`validate_form` returns the problems of a form, each with the field it belongs to and a message
that says what is wrong and what to do. The file comes from the model field's header read
(`FileFacts`, None while it is read or when the file is not usable); the operation and its value
are checked against the same choices the page offers (`convert_choices`), so what the page greys
out is also refused here. The output is checked like the destination of the commands
(`core.output_destination`).
"""

from pathlib import Path

from anima_merger.i18n import t
from anima_merger.viewmodel.convert_choices import (
    Choice,
    blocks_choices,
    find,
    format_choices,
    operation_choices,
    precision_choices,
    prefix_choices,
    source_choices,
)
from anima_merger.viewmodel.convert_form import (
    ConvertForm,
    ConvertOperation,
    InvalidConvertForm,
    parse_generation,
)
from anima_merger.viewmodel.form_checks import FormProblem, output_problems
from anima_merger.viewmodel.model_summary import FileFacts, ModelPathError, check_model_path


def _file_problems(form: ConvertForm, facts: FileFacts | None) -> list[FormProblem]:
    text = form.file.strip()
    if not text:
        return [FormProblem("file", t("Choose the file to work on: a checkpoint or a LoRA."))]
    try:
        check_model_path(text)
    except ModelPathError as problem:
        return [FormProblem("file", t("File: {problem}", problem=problem))]
    if facts is None:
        return [
            FormProblem(
                "file",
                t(
                    "The file cannot be used yet. If its file is still being read, wait a "
                    "moment; otherwise read the message under the field and choose another file."
                ),
            )
        ]
    return []


def _choice_problem(
    field: str, choices: tuple[Choice, ...], value: str, unknown: str
) -> list[FormProblem]:
    found = find(choices, value)
    if found is None:
        return [FormProblem(field, unknown)]
    return [] if found.allowed else [FormProblem(field, found.reason)]


def _blocked(field: str, choices: tuple[Choice, ...], value: str) -> list[FormProblem]:
    """The reason the value is not allowed, if it is one of the choices and is not."""
    found = find(choices, value.strip())
    return [FormProblem(field, found.reason)] if found is not None and not found.allowed else []


def _remap_problems(form: ConvertForm, facts: FileFacts | None) -> list[FormProblem]:
    try:
        parse_generation(form.source_blocks, "source-blocks", automatic_ok=True)
    except InvalidConvertForm as problem:
        return [FormProblem("source-blocks", str(problem))]
    try:
        parse_generation(form.target_blocks, "blocks", automatic_ok=False)
    except InvalidConvertForm as problem:
        return [FormProblem("blocks", str(problem))]
    source = _blocked("source-blocks", source_choices(facts), form.source_blocks)
    if source:
        return source
    return _blocked("blocks", blocks_choices(facts, form.source_blocks), form.target_blocks)


def _value_problems(form: ConvertForm, facts: FileFacts | None) -> list[FormProblem]:
    if form.operation is ConvertOperation.PRECISION:
        return _choice_problem(
            "precision",
            precision_choices(facts),
            form.precision,
            t("Choose the precision from the list."),
        )
    if form.operation is ConvertOperation.LORA_FORMAT:
        return _choice_problem(
            "format", format_choices(facts), form.lora_format, t("Choose the format from the list.")
        )
    if form.operation is ConvertOperation.PREFIX:
        return _choice_problem(
            "prefix", prefix_choices(facts), form.prefix, t("Choose the prefix from the list.")
        )
    return _remap_problems(form, facts)


def _operation_problems(form: ConvertForm, facts: FileFacts | None) -> list[FormProblem]:
    problems = _choice_problem(
        "operation", operation_choices(facts), form.operation.value, t("Choose an operation.")
    )
    return problems or _value_problems(form, facts)


def validate_form(form: ConvertForm, facts: FileFacts | None) -> tuple[FormProblem, ...]:
    """The problems of `form`, in the order of the page; empty when it can be run. `facts` are
    those of the file chosen (None: not known yet, or not a usable file)."""
    file = form.file.strip()
    return (
        *_file_problems(form, facts),
        *(_operation_problems(form, facts) if facts is not None else ()),
        *output_problems(form.out, [Path(file)] if file else []),
    )
