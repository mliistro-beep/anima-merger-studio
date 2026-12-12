"""What the Resize LoRA page checks before it runs anything, in plain words (no Qt).

`validate_form` returns the problems of a form, each with the field it belongs to and a message
that says what is wrong and what to do, in the order of the page. It reads the file system only to
look (the LoRA exists; the output is a new `.safetensors` and the table a new `.csv`, each in an
existing folder: the same checks `lora-resize --check` runs). The block count and the facts of
the LoRA come from the header read by the model field (`FileFacts`); a file that is not known
(still being read, or not usable) is a problem of its own.

What is checked is what the command refuses for the options of the form:

- the fixed rank method needs a rank; another method takes the rank as a maximum and needs its
  number in its own range; a rank above the ranks of the file is no problem (a module never goes
  above its own rank: the check of the command only notes it);
- a generation below what the blocks of the file need;
- the PEFT format with a text encoder part, and leaving out the text encoder part of a LoRA that
  has nothing else (the command then has nothing left to write);
- the output, and the table (a new `.csv`, not the output).

What needs the tensors (sizes, ranks, the energy kept) is left to the check of the command.
"""

import os
from pathlib import Path

from anima_merger.core.analyze_export import check_csv_destination
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.i18n import t
from anima_merger.viewmodel.convert_choices import find, source_choices
from anima_merger.viewmodel.form_checks import FormProblem, capital, file_problems, output_problems
from anima_merger.viewmodel.lora_resize_form import (
    KEEP_PRECISION,
    LORA_FORMATS,
    METADATA_MODES,
    PRECISIONS,
    InvalidLoraResizeForm,
    LoraResizeForm,
    check_choice,
    parse_made_for,
    rank_options,
)
from anima_merger.viewmodel.model_summary import FileFacts


def _lora_problems(form: LoraResizeForm, count: int | None) -> list[FormProblem]:
    text = form.lora.strip()
    if not text:
        return [FormProblem("lora", t("Choose the LoRA to resize."))]
    return file_problems(
        "lora",
        text,
        count,
        unusable=lambda problem: t("The LoRA to resize: {problem}", problem=problem),
        not_ready=t(
            "The LoRA cannot be used yet. If its file is still being read, wait a moment; "
            "otherwise read the message under the field and choose another file."
        ),
    )


def _rank_problems(form: LoraResizeForm) -> list[FormProblem]:
    """The rank, the rank method and its number (one problem: each needs the one before)."""
    try:
        rank_options(form)
    except InvalidLoraResizeForm as problem:
        return [FormProblem(problem.field, str(problem))]
    return []


def _generation_problems(form: LoraResizeForm, facts: FileFacts | None) -> list[FormProblem]:
    """The generation chosen: not a generation, or below what the blocks of the file need."""
    try:
        parse_made_for(form.source_blocks)
    except InvalidLoraResizeForm as problem:
        return [FormProblem(problem.field, str(problem))]
    chosen = find(source_choices(facts), form.source_blocks.strip())
    if chosen is None or chosen.allowed or facts is None or facts.block_count is None:
        return []
    # worded here, not with the reason of `source_choices` (shared with Convert, where the field
    # is not advanced-only): this page says where the field is
    text = t(
        "This LoRA has modules in blocks that only a generation of {floor} blocks or more has, "
        "so it cannot be made for {blocks}. Choose {floor} or more, or Automatic, in the field "
        "Made for (in Advanced mode).",
        floor=facts.block_count,
        blocks=chosen.value,
    )
    return [FormProblem("source-blocks", text)]


def _choice_problems(form: LoraResizeForm) -> list[FormProblem]:
    """The metadata mode, the format and the precision, each on its own."""
    found: list[FormProblem] = []
    for value, choices, field in (
        (form.metadata, METADATA_MODES, "metadata"),
        (form.file_format, LORA_FORMATS, "format"),
        (form.precision, (KEEP_PRECISION, *PRECISIONS), "precision"),
    ):
        try:
            check_choice(value, choices, field)
        except InvalidLoraResizeForm as problem:
            found.append(FormProblem(problem.field, str(problem)))
    return found


def _only_text_encoder(facts: FileFacts | None) -> bool:
    """A LoRA with a text encoder part and no module of the transformer at all (modules outside
    the blocks, such as the final layer, count as transformer modules: the command keeps them)."""
    return facts is not None and facts.has_text_encoder and facts.dit_modules == 0


def _text_encoder_problems(form: LoraResizeForm, facts: FileFacts | None) -> list[FormProblem]:
    """The PEFT format has no place for a text encoder part, and a LoRA that is only that part
    has nothing left when it is left out: the command refuses both."""
    if facts is None or not facts.has_text_encoder:
        return []
    if _only_text_encoder(facts):
        if form.no_te:
            return [
                FormProblem(
                    "no-te",
                    t(
                        "This LoRA has only a text encoder part, so leaving it out leaves "
                        'nothing to write. Untick "Leave the text encoder part out" (in '
                        "Advanced mode)."
                    ),
                )
            ]
        if form.file_format == "peft":
            return [
                FormProblem(
                    "format",
                    t(
                        "The PEFT format cannot hold a text encoder part, and this LoRA has "
                        "only a text encoder part. Choose the kohya format (in Advanced mode)."
                    ),
                )
            ]
        return []
    if form.file_format == "peft" and not form.no_te:
        return [
            FormProblem(
                "format",
                t(
                    "The PEFT format cannot hold a text encoder part, and this LoRA has one. "
                    'Choose the kohya format, or tick "Leave the text encoder part out" (both '
                    "fields are in Advanced mode)."
                ),
            )
        ]
    return []


def _csv_problems(form: LoraResizeForm) -> list[FormProblem]:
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
    form: LoraResizeForm, count: int | None, facts: FileFacts | None
) -> tuple[FormProblem, ...]:
    """The problems of `form`, in the order of the page; empty when it can be run. `count` is
    the smallest generation that holds the blocks of the LoRA (None: not known) and `facts` what
    the header of its file says (None: not known)."""
    sources = [Path(form.lora.strip())] if form.lora.strip() else []
    return (
        *_lora_problems(form, count),
        *_rank_problems(form),
        *_generation_problems(form, facts),
        *_choice_problems(form),
        *_text_encoder_problems(form, facts),
        *_csv_problems(form),
        *output_problems(form.out, sources),
    )
