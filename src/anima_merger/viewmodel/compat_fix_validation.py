"""What the Fix conflict page checks before it runs anything, in plain words (no Qt).

`validate_form` returns the problems of a form, each with the field it belongs to and a message
that says what is wrong and what to do, in the order of the page. It reads the file system only to
look (the LoRAs exist and are two different files; the output is a new `.safetensors` and the JSON
a new `.json`, each in an existing folder). The block count and the facts of each LoRA come from
the header read by its model field (`FileState`); a file that is not known yet (still being read,
or not usable) is a problem of its own.

What is checked is what the command refuses for the options of the form:

- the same file twice (a link to the same file counts as the same, as in the core);
- the two LoRAs of two generations: the fix does not remap. The generation of each is decided as
  the core decides it (`lora_merge_generations`: the one chosen, else the stamp of an earlier
  remap, else the smallest that holds its blocks), and a chosen one below the blocks of its file;
- the amount, the directions and the blocks, and blocks that the generation does not have;
- the JSON (a new `.json`, not the output) and the output.

What needs the tensors (nothing to correct, a module of a rank too large) is left to the check
of the command.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.analyze_export import check_json_destination
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.i18n import N_, t
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_fix_form import (
    CompatFixForm,
    InvalidCompatFixForm,
    check_choices,
    parse_amount,
    parse_blocks,
    parse_directions,
    parse_made_for,
)
from anima_merger.viewmodel.convert_choices import find, source_choices
from anima_merger.viewmodel.form_checks import FormProblem, capital, file_problems, output_problems
from anima_merger.viewmodel.lora_merge_generations import made_for_list
from anima_merger.viewmodel.lora_row_checks import lora_floor
from anima_merger.viewmodel.model_summary import FileFacts


@dataclass(frozen=True)
class FileState:
    """What the model field of a LoRA knows: the block count of its header and its facts (None:
    not known yet, or not a usable LoRA)."""

    count: int | None
    facts: FileFacts | None

    @property
    def floor(self) -> int | None:
        """The smallest generation that holds the LoRA, as the core counts it."""
        return lora_floor(self.count, self.facts)


_REFERENCE_EMPTY = N_("Choose the reference LoRA: the one that is kept as it is.")
_REFERENCE_UNUSABLE = N_("The reference LoRA: {problem}")
_REFERENCE_NOT_READY = N_(
    "The reference LoRA cannot be used yet. If its file is still being read, wait a moment; "
    "otherwise read the message under the field and choose another file."
)
_FIX_EMPTY = N_("Choose the LoRA to fix: the one that is written again without the common part.")
_FIX_UNUSABLE = N_("The LoRA to fix: {problem}")
_FIX_NOT_READY = N_(
    "The LoRA to fix cannot be used yet. If its file is still being read, wait a moment; "
    "otherwise read the message under the field and choose another file."
)
_REFERENCE_BELOW_FLOOR = N_(
    "The reference has modules in blocks that only a generation of {floor} blocks or more has, "
    "so it cannot be made for {blocks}. Choose {floor} or more, or Automatic, in the field "
    "Reference made for (in Advanced mode)."
)
_FIX_BELOW_FLOOR = N_(
    "The LoRA to fix has modules in blocks that only a generation of {floor} blocks or more "
    "has, so it cannot be made for {blocks}. Choose {floor} or more, or Automatic, in the field "
    "LoRA to fix made for (in Advanced mode)."
)


def _file_problems(field: str, text: str, count: int | None) -> list[FormProblem]:
    reference = field == "reference"
    if not text.strip():
        return [FormProblem(field, t(_REFERENCE_EMPTY) if reference else t(_FIX_EMPTY))]

    def unusable(problem: str) -> str:
        if reference:
            return t(_REFERENCE_UNUSABLE, problem=problem)
        return t(_FIX_UNUSABLE, problem=problem)

    not_ready = t(_REFERENCE_NOT_READY) if reference else t(_FIX_NOT_READY)
    return file_problems(field, text.strip(), count, unusable=unusable, not_ready=not_ready)


def _same_file(first: str, second: str) -> bool:
    try:
        return os.path.samefile(first, second)
    except OSError:
        return os.path.abspath(first) == os.path.abspath(second)


def _same_file_problems(form: CompatFixForm) -> list[FormProblem]:
    if not _same_file(form.reference.strip(), form.fix.strip()):
        return []
    text = t(
        "The reference and the LoRA to fix are the same file, so there is nothing to remove. "
        "Choose two different LoRAs."
    )
    return [FormProblem("fix", text)]


def _made_for_problems(text: str, field: str, facts: FileFacts | None) -> list[FormProblem]:
    """The generation chosen for one LoRA: not a generation, or below its blocks."""
    try:
        parse_made_for(text, field)
    except InvalidCompatFixForm as problem:
        return [FormProblem(problem.field, str(problem))]
    chosen = find(source_choices(facts), text.strip())
    if chosen is None or chosen.allowed or facts is None or facts.block_count is None:
        return []
    words = {"floor": facts.block_count, "blocks": chosen.value}
    text = (
        t(_REFERENCE_BELOW_FLOOR, **words)
        if field == "reference-blocks"
        else t(_FIX_BELOW_FLOOR, **words)
    )
    return [FormProblem(field, text)]


def made_for(text: str, file: FileState) -> int | None:
    """The generation a LoRA is read against, as the core decides it (None: not known)."""
    row = BakeLoraRow(source_blocks=text)
    return made_for_list([row], [file.floor], [file.facts])[0]


def _generation_problems(
    form: CompatFixForm, reference: FileState, fix: FileState
) -> list[FormProblem]:
    first, second = made_for(form.reference_blocks, reference), made_for(form.fix_blocks, fix)
    if first is None or second is None or first == second:
        return []
    text = t(
        "The reference is made for {first} blocks and the LoRA to fix for {second} blocks, and "
        "the fix does not remap. Remap one of them to the generation of the other with the "
        "Convert and remap page first, or, if a guess is wrong, choose the right generation in "
        "Reference made for or LoRA to fix made for (in Advanced mode).",
        first=first,
        second=second,
    )
    return [FormProblem("fix", text)]


def _value_problems(form: CompatFixForm, generation: int | None) -> list[FormProblem]:
    """The amount, the directions and the blocks, each on its own."""
    found: list[FormProblem] = []
    for read, text in ((parse_amount, form.amount), (parse_directions, form.directions)):
        try:
            read(text)
        except InvalidCompatFixForm as problem:
            found.append(FormProblem(problem.field, str(problem)))
    try:
        blocks = parse_blocks(form.blocks)
    except InvalidCompatFixForm as problem:
        return [*found, FormProblem(problem.field, str(problem))]
    if blocks is not None and generation is not None and max(blocks) >= generation:
        outside = sorted(block for block in blocks if block >= generation)
        text = t(
            "The LoRAs are made for {blocks} blocks, numbered 0 to {last}, so there is no block "
            "{outside}. Correct the blocks to correct (in Advanced mode), or leave the field "
            "empty to correct every block.",
            blocks=generation,
            last=generation - 1,
            outside=", ".join(str(block) for block in outside),
        )
        found.append(FormProblem("blocks", text))
    return found


def _choice_problems(form: CompatFixForm) -> list[FormProblem]:
    try:
        check_choices(form)
    except InvalidCompatFixForm as problem:
        return [FormProblem(problem.field, str(problem))]
    return []


def _json_problems(form: CompatFixForm) -> list[FormProblem]:
    """The JSON is optional: a new `.json` in an existing folder, and not the output."""
    text = form.json.strip()
    if not text:
        return []
    if form.out.strip() and os.path.abspath(text) == os.path.abspath(form.out.strip()):
        return [
            FormProblem(
                "json",
                t(
                    "The JSON file must not be the output LoRA file. Choose another name for "
                    "the report, ending in .json, in the field JSON report (in Advanced mode). "
                    "Check can run meanwhile: only Start writes the report."
                ),
            )
        ]
    try:
        check_json_destination(text)
    except SafeWriteError as problem:
        return [
            FormProblem(
                "json",
                t(
                    "The JSON file cannot be used (field JSON report, in Advanced mode). {problem} "
                    "Check can run meanwhile: only Start writes the report.",
                    problem=capital(str(problem)),
                ),
            )
        ]
    return []


def validate_form(
    form: CompatFixForm, reference: FileState, fix: FileState
) -> tuple[FormProblem, ...]:
    """The problems of `form`, in the order of the page; empty when it can be run. `reference`
    and `fix` are what the model fields know of the two LoRAs."""
    files = (
        *_file_problems("reference", form.reference, reference.floor),
        *_file_problems("fix", form.fix, fix.floor),
    )
    if not files:
        files = (*files, *_same_file_problems(form))
    made_for_found = (
        *_made_for_problems(form.reference_blocks, "reference-blocks", reference.facts),
        *_made_for_problems(form.fix_blocks, "fix-blocks", fix.facts),
    )
    generations = [] if made_for_found else _generation_problems(form, reference, fix)
    generation = made_for(form.reference_blocks, reference) if not generations else None
    sources = [Path(text.strip()) for text in (form.reference, form.fix) if text.strip()]
    return (
        *files,
        *generations,
        *made_for_found,
        *_value_problems(form, None if made_for_found else generation),
        *_choice_problems(form),
        *_json_problems(form),
        *output_problems(form.out, sources),
    )
