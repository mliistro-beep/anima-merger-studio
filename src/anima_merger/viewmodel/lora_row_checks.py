"""The checks of one LoRA row that the Bake and Merge LoRA forms make the same way (no Qt).

A row is a `BakeLoraRow` (file, strength, block weights, generation). Each function returns
`FormProblem` values with a message that says what is wrong and what to do; the fields are named
`lora-N` (the file), `lora-N-strength`, `lora-N-weights` and `lora-N-source-blocks`, with N
counted from 0. The same file twice is allowed (the command only warns): `duplicate_row_notes`
says so.
"""

import os
from collections import defaultdict
from collections.abc import Sequence

from anima_merger.core.arch import lora_generation
from anima_merger.i18n import t
from anima_merger.viewmodel.bake_form import (
    BakeLoraRow,
    InvalidBakeForm,
    parse_source_blocks,
    parse_strength,
    weights_is_default,
)
from anima_merger.viewmodel.form_checks import FormProblem, file_problems
from anima_merger.viewmodel.model_summary import FileFacts


def lora_floor(count: int | None, facts: FileFacts | None) -> int | None:
    """The smallest generation that holds the blocks of a LoRA file, as the core counts it: the
    block count of the header, or for a LoRA with only text encoder modules (no block at all)
    the base generation, where `identify_lora` starts. None: the file is not known yet or is not
    a LoRA."""
    if count is not None:
        return count
    if facts is not None and facts.is_lora:
        return lora_generation().blocks
    return None


def file_of_row_problems(row: BakeLoraRow, index: int, count: int | None) -> list[FormProblem]:
    """The problems of the file of a row: none chosen, not a usable path, or a header not read
    yet (`count` is the smallest generation that holds its blocks, None: not known)."""
    number, field = index + 1, f"lora-{index}"
    text = row.path.strip()
    if not text:
        return [
            FormProblem(
                field, t("Choose the file of LoRA {number}, or remove the row.", number=number)
            )
        ]
    return file_problems(
        field,
        text,
        count,
        unusable=lambda problem: t("LoRA {number}: {problem}", number=number, problem=problem),
        not_ready=t(
            "LoRA {number} cannot be used yet. If its file is still being read, wait a "
            "moment; otherwise read the message under the field and choose another file.",
            number=number,
        ),
    )


def strength_problems(row: BakeLoraRow, index: int) -> list[FormProblem]:
    """The problem of the strength typed in a row, if it is not a number."""
    try:
        parse_strength(row.strength, f"lora-{index}-strength", index + 1)
    except InvalidBakeForm as problem:
        return [FormProblem(problem.field, str(problem))]
    return []


def source_blocks_problems(row: BakeLoraRow, index: int) -> tuple[int | None, list[FormProblem]]:
    """The generation chosen in a row (None: Automatic), and its problem when it is not one."""
    field = f"lora-{index}-source-blocks"
    try:
        return parse_source_blocks(row.source_blocks, field, index + 1), []
    except InvalidBakeForm as problem:
        return None, [FormProblem(field, str(problem))]


def below_floor_text(number: int, found: int, chosen: int) -> str:
    """A generation chosen that is below what the blocks of the file need."""
    return t(
        "LoRA {number} holds at least {found} blocks, so it cannot be set as made for {chosen}. "
        "Choose {found} or more, or Automatic.",
        number=number,
        found=found,
        chosen=chosen,
    )


def names_of(numbers: list[int]) -> str:
    """`LoRA 1 and LoRA 2`, or `LoRA 1, LoRA 2 and LoRA 3`: each name and the joining word are
    their own texts, so a language can word the list its own way."""
    labels = [t("LoRA {number}", number=n) for n in numbers]
    if len(labels) == 1:
        return labels[0]
    return t("{head} and {last}", head=", ".join(labels[:-1]), last=labels[-1])


def duplicate_row_notes(rows: Sequence[BakeLoraRow]) -> tuple[str, ...]:
    """A note for each LoRA file that is in the rows more than once: allowed, not a problem."""
    places: dict[str, list[int]] = defaultdict(list)
    for number, row in enumerate(rows, start=1):
        if row.path.strip():
            places[os.path.abspath(row.path.strip())].append(number)
    return tuple(
        t(
            "{names} are the same file. That is allowed (for example with different block "
            "weights); the check will warn about it as a reminder.",
            names=names_of(numbers),
        )
        for numbers in places.values()
        if len(numbers) > 1
    )


def hidden_row_changes(rows: Sequence[BakeLoraRow]) -> list[str]:
    """The Advanced options of the rows (block weights, generation) that Simple mode hides and
    that are not at their default, in words."""
    found: list[str] = []
    for number, row in enumerate(rows, start=1):
        if not weights_is_default(row.weights):
            found.append(
                t(
                    "block weights of LoRA {number} ({weights})",
                    number=number,
                    weights=row.weights.strip(),
                )
            )
        if row.source_blocks.strip():
            found.append(
                t(
                    "generation of LoRA {number}: {blocks} blocks",
                    number=number,
                    blocks=row.source_blocks.strip(),
                )
            )
    return found
