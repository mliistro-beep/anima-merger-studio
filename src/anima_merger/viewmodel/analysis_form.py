"""The Analysis page as plain values, what it checks before a read, and the note of what Simple
mode hides (no Qt).

The page has two modes: one file (a checkpoint or a LoRA, found from its header) and the
comparison of two checkpoints. What is checked is what `analyze` and `compare` refuse for the
options of the form: no file, a path that is not a usable `.safetensors` file, a generation the
LoRA was made for that is not 28, 40 or 52 blocks, below what the blocks of the LoRA need, or set
for a checkpoint; for a comparison, two usable checkpoints (their block counts are known once the
fields have read them; two generations can be compared, the report says what was left out).
Nothing else needs a check before the read, which writes nothing.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from anima_merger.core.arch import GENERATIONS
from anima_merger.core.io import short_text
from anima_merger.i18n import t
from anima_merger.viewmodel.bake_form import MAX_NUMBER_DIGITS
from anima_merger.viewmodel.convert_choices import find, source_choices
from anima_merger.viewmodel.form_checks import FormProblem, file_problems
from anima_merger.viewmodel.hidden_note import hidden_note_text
from anima_merger.viewmodel.listing import or_list
from anima_merger.viewmodel.model_summary import FileFacts, ModelPathError, check_model_path

AUTOMATIC: Final = ""


class AnalysisMode(StrEnum):
    FILE = "file"
    COMPARE = "compare"


@dataclass(frozen=True)
class AnalysisForm:
    mode: AnalysisMode = AnalysisMode.FILE
    file: str = ""
    header_only: bool = False
    source_blocks: str = AUTOMATIC
    a: str = ""
    b: str = ""


def made_for(text: str) -> int | None:
    """The generation typed (28, 40 or 52), None for Automatic; raises ValueError otherwise."""
    stripped = text.strip()
    if not stripped:
        return None
    # the length is bounded first: int() refuses a text of thousands of digits
    if (
        stripped.isascii()
        and stripped.isdigit()
        and len(stripped) <= MAX_NUMBER_DIGITS
        and int(stripped) in GENERATIONS
    ):
        return int(stripped)
    raise ValueError(stripped)


def _source_blocks_problems(form: AnalysisForm, facts: FileFacts | None) -> list[FormProblem]:
    try:
        chosen = made_for(form.source_blocks)
    except ValueError:
        return [
            FormProblem(
                "source-blocks",
                t(
                    "The generation the LoRA was made for (field Made for, in Advanced mode) "
                    "must be {sizes} blocks, or Automatic, and {value} is not. Choose one from "
                    "the list",
                    sizes=or_list(list(GENERATIONS)),
                    value=short_text(form.source_blocks.strip()),
                ),
            )
        ]
    if chosen is None or facts is None:
        return []
    if not facts.is_lora:
        return [
            FormProblem(
                "source-blocks",
                t(
                    "This file is a checkpoint, and the generation a LoRA was made for applies "
                    "to LoRAs only. Set Made for back to Automatic (in Advanced mode)."
                ),
            )
        ]
    found = find(source_choices(facts), str(chosen))
    if found is None or found.allowed or facts.block_count is None:
        return []
    return [
        FormProblem(
            "source-blocks",
            t(
                "This LoRA has modules in blocks that only a generation of {floor} blocks or "
                "more has, so it cannot be made for {blocks}. Choose {floor} or more, or "
                "Automatic, in the field Made for (in Advanced mode).",
                floor=facts.block_count,
                blocks=chosen,
            ),
        )
    ]


def _file_problems(form: AnalysisForm, facts: FileFacts | None) -> list[FormProblem]:
    text = form.file.strip()
    if not text:
        return [FormProblem("file", t("Choose the checkpoint or LoRA to analyze."))]
    try:
        check_model_path(text)
    except ModelPathError as problem:
        return [FormProblem("file", t("The file to analyze: {problem}", problem=problem))]
    return _source_blocks_problems(form, facts)


def _checkpoint_problems(field: str, text: str, count: int | None) -> list[FormProblem]:
    letter = field.upper()
    if not text.strip():
        return [FormProblem(field, t("Choose checkpoint {letter}.", letter=letter))]
    return file_problems(
        field,
        text.strip(),
        count,
        unusable=lambda problem: t(
            "Checkpoint {letter}: {problem}", letter=letter, problem=problem
        ),
        not_ready=t(
            "Checkpoint {letter} cannot be used yet. If its file is still being read, wait a "
            "moment; otherwise read the message under the field and choose another checkpoint.",
            letter=letter,
        ),
    )


def validate_form(
    form: AnalysisForm,
    facts: FileFacts | None,
    a_count: int | None,
    b_count: int | None,
) -> tuple[FormProblem, ...]:
    """The problems of `form` for its mode, in the order of the page; empty when it can run.
    `facts` are those of the file of the first mode (None: not known), the counts are the blocks
    of the two checkpoints of a comparison (None: not known yet, or not a usable checkpoint)."""
    if form.mode is AnalysisMode.FILE:
        return tuple(_file_problems(form, facts))
    return (
        *_checkpoint_problems("a", form.a, a_count),
        *_checkpoint_problems("b", form.b, b_count),
    )


def hidden_note(form: AnalysisForm) -> str:
    """The note for Simple mode: the Advanced options of the first mode that are set."""
    if form.mode is not AnalysisMode.FILE:
        return ""
    found: list[str] = []
    if form.header_only:
        found.append(t("only the header is read (no integrity check and no norms)"))
    if form.source_blocks.strip():
        found.append(
            t(
                "the generation the LoRA is made for: {blocks} blocks",
                blocks=form.source_blocks.strip(),
            )
        )
    return hidden_note_text(tuple(found))
