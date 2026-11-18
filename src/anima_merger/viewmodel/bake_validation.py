"""What the Bake page checks before it runs anything, in plain words (no Qt).

`validate_form` returns the problems of a form, each with the field it belongs to and a message
that says what is wrong and what to do. It reads the file system only to look (the files and the
text encoder folder exist, the output is a new `.safetensors` in an existing folder:
`core.output_destination`, the same check `bake --check` runs). The block counts come from the
headers read by the model fields: the checkpoint's, and for each LoRA the smallest generation that
holds its blocks; a file whose count is not known (still being read, or not usable) is a problem
of its own. The same LoRA twice is allowed (the command only warns): `duplicate_notes` says so.
"""

import os
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import short_text
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_text import parse_weights
from anima_merger.i18n import t
from anima_merger.viewmodel.bake_form import (
    MAX_LORAS,
    BakeForm,
    BakeLoraRow,
    InvalidBakeForm,
    parse_source_blocks,
    parse_strength,
    weights_is_default,
)
from anima_merger.viewmodel.form_checks import (
    FormProblem,
    capital,
    file_problems,
    output_problems,
    precision_problems,
)


def _checkpoint_problems(form: BakeForm, count: int | None) -> list[FormProblem]:
    text = form.checkpoint.strip()
    if not text:
        return [FormProblem("checkpoint", t("Choose the checkpoint to bake the LoRAs into."))]
    return file_problems(
        "checkpoint",
        text,
        count,
        unusable=lambda problem: t("Checkpoint: {problem}", problem=problem),
        not_ready=t(
            "The checkpoint cannot be used yet. If its file is still being read, wait a "
            "moment; otherwise read the message under the field and choose another file."
        ),
    )


def _generation_problems(
    row: BakeLoraRow, index: int, checkpoint_count: int | None, found: int
) -> list[FormProblem]:
    """The generation of the LoRA against the checkpoint (an explicit one decides, else the
    smallest generation that holds the blocks of the file)."""
    number = index + 1
    field = f"lora-{index}-source-blocks"
    try:
        chosen = parse_source_blocks(row.source_blocks, field, number)
    except InvalidBakeForm as problem:
        return [FormProblem(field, str(problem))]
    if chosen is not None and chosen < found:
        return [FormProblem(field, _below_floor_text(number, found, chosen))]
    if checkpoint_count is None:
        return []
    if chosen is None and found > checkpoint_count:
        return [FormProblem(f"lora-{index}", _too_large_text(number, found, checkpoint_count))]
    if chosen is not None and chosen > checkpoint_count:
        return [FormProblem(field, _set_too_large_text(number, chosen, checkpoint_count))]
    return []


def _below_floor_text(number: int, found: int, chosen: int) -> str:
    return t(
        "LoRA {number} holds at least {found} blocks, so it cannot be set as made for {chosen}. "
        "Choose {found} or more, or Automatic.",
        number=number,
        found=found,
        chosen=chosen,
    )


def _too_large_text(number: int, found: int, checkpoint_count: int) -> str:
    return t(
        "LoRA {number} holds at least {found} blocks but the checkpoint has {checkpoint}: a "
        "LoRA for more blocks than the checkpoint is refused. Choose a checkpoint with enough "
        "blocks, or another LoRA.",
        number=number,
        found=found,
        checkpoint=checkpoint_count,
    )


def _set_too_large_text(number: int, chosen: int, checkpoint_count: int) -> str:
    return t(
        "LoRA {number} is set as made for {chosen} blocks, which is more blocks than the "
        "checkpoint ({checkpoint}): that is refused. Choose the generation the LoRA was really "
        "made for, Automatic, or a larger checkpoint.",
        number=number,
        chosen=chosen,
        checkpoint=checkpoint_count,
    )


def _option_problems(
    row: BakeLoraRow, index: int, checkpoint_count: int | None
) -> list[FormProblem]:
    number = index + 1
    problems: list[FormProblem] = []
    try:
        parse_strength(row.strength, f"lora-{index}-strength", number)
    except InvalidBakeForm as problem:
        problems.append(FormProblem(problem.field, str(problem)))
    if (
        checkpoint_count in GENERATIONS
        and checkpoint_count is not None
        and not weights_is_default(row.weights)
    ):
        try:
            parse_weights(build_profile(GENERATIONS[checkpoint_count]), row.weights)
        except WeightsError as problem:
            text = t(
                "LoRA {number}, weights: {problem}", number=number, problem=capital(str(problem))
            )
            problems.append(FormProblem(f"lora-{index}-weights", text))
    return problems


def _one_lora_problems(
    row: BakeLoraRow, index: int, checkpoint_count: int | None, count: int | None
) -> list[FormProblem]:
    number, field = index + 1, f"lora-{index}"
    text = row.path.strip()
    if not text:
        return [
            FormProblem(
                field, t("Choose the file of LoRA {number}, or remove the row.", number=number)
            )
        ]
    unusable = file_problems(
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
    if unusable or count is None:
        return unusable
    return [
        *_generation_problems(row, index, checkpoint_count, count),
        *_option_problems(row, index, checkpoint_count),
    ]


def _lora_problems(
    form: BakeForm, checkpoint_count: int | None, counts: Sequence[int | None]
) -> list[FormProblem]:
    if not form.loras:
        return [FormProblem("loras", t("Add at least one LoRA to bake in."))]
    if len(form.loras) > MAX_LORAS:
        return [
            FormProblem(
                "loras",
                t(
                    "{count} LoRAs are in the list, but a bake takes at most {maximum}. Remove "
                    "some, or bake them in two steps (the result of the first is the checkpoint "
                    "of the second).",
                    count=len(form.loras),
                    maximum=MAX_LORAS,
                ),
            )
        ]
    problems: list[FormProblem] = []
    for index, row in enumerate(form.loras):
        count = counts[index] if index < len(counts) else None
        problems.extend(_one_lora_problems(row, index, checkpoint_count, count))
    return problems


def _folder_problems(form: BakeForm) -> list[FormProblem]:
    text = form.te_dir.strip()
    if text and not Path(text).is_dir():
        return [
            FormProblem(
                "te-dir",
                t(
                    "The folder for the text encoder files, {folder}, is not an existing "
                    "folder. Create it, choose another one, or clear the field.",
                    folder=short_text(text),
                ),
            )
        ]
    return []


def _output_problems(form: BakeForm) -> list[FormProblem]:
    return output_problems(form.out, [Path(text) for text in _source_texts(form)])


def _source_texts(form: BakeForm) -> list[str]:
    texts = [form.checkpoint.strip(), *(row.path.strip() for row in form.loras)]
    return [text for text in texts if text]


def validate_form(
    form: BakeForm, checkpoint_count: int | None, lora_counts: Sequence[int | None]
) -> tuple[FormProblem, ...]:
    """The problems of `form`, in the order of the page; empty when it can be run.
    `checkpoint_count` is the block count of the checkpoint and `lora_counts` the smallest
    generation of each LoRA row (None: not known)."""
    return (
        *_checkpoint_problems(form, checkpoint_count),
        *_lora_problems(form, checkpoint_count, lora_counts),
        *_folder_problems(form),
        *_output_problems(form),
        *precision_problems(form.precision),
    )


def _names(numbers: list[int]) -> str:
    """`LoRA 1 and LoRA 2`, or `LoRA 1, LoRA 2 and LoRA 3`: each name and the joining word are
    their own texts, so a language can word the list its own way."""
    labels = [t("LoRA {number}", number=n) for n in numbers]
    return t("{head} and {last}", head=", ".join(labels[:-1]), last=labels[-1])


def duplicate_notes(form: BakeForm) -> tuple[str, ...]:
    """A note for each LoRA file that is in the list more than once: allowed, not a problem."""
    places: dict[str, list[int]] = defaultdict(list)
    for number, row in enumerate(form.loras, start=1):
        if row.path.strip():
            places[os.path.abspath(row.path.strip())].append(number)
    return tuple(
        t(
            "{names} are the same file. That is allowed (for example with different block "
            "weights); the check will warn about it as a reminder.",
            names=_names(numbers),
        )
        for numbers in places.values()
        if len(numbers) > 1
    )
