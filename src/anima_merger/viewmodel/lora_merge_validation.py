"""What the Merge LoRA page checks before it runs anything, in plain words (no Qt).

`validate_form` returns the problems of a form, each with the field it belongs to and a message
that says what is wrong and what to do. It reads the file system only to look (the files exist,
the output is a new `.safetensors` in an existing folder: `core.output_destination`, the same
check `lora-merge --check` runs). The block counts come from the headers read by the model
fields: for each LoRA the smallest generation that holds its blocks, and what else the header says
(`FileFacts`: the stamp of an earlier remap, a text encoder part); a file whose count is not known
(still being read, or not usable) is a problem of its own.

There is no checkpoint here. The block weights of every LoRA are written for the generation the
merge ends in, the largest generation among the LoRAs (`lora_merge_generations`, the rule of
`core.lora_merge_prepare`): that is what the weights are checked against, and a text that fits
only the generation of its own LoRA says which LoRA decided the target. The same LoRA twice is
allowed (the command only warns): `duplicate_notes` says so. What needs the tensors (sizes that
differ, a rank the modules cannot hold) is left to the check of the command.
"""

from collections.abc import Sequence
from pathlib import Path

from anima_merger.i18n import t
from anima_merger.viewmodel.bake_form import (
    DEFAULT_STRENGTH,
    BakeLoraRow,
    InvalidBakeForm,
    parse_strength,
)
from anima_merger.viewmodel.form_checks import FormProblem, output_problems
from anima_merger.viewmodel.lora_merge_form import (
    MAX_LORAS,
    SVD_MODE,
    InvalidLoraMergeForm,
    LoraMergeForm,
    check_choices,
    rank_options,
)
from anima_merger.viewmodel.lora_merge_generations import (
    deciding_number,
    made_for_list,
    target_blocks,
)
from anima_merger.viewmodel.lora_row_checks import (
    duplicate_row_notes,
    file_of_row_problems,
    names_of,
    strength_problems,
)
from anima_merger.viewmodel.lora_target_checks import generation_problems, weights_problems
from anima_merger.viewmodel.model_summary import FileFacts


def _count_of(counts: Sequence[int | None], index: int) -> int | None:
    return counts[index] if index < len(counts) else None


def _row_problems(form: LoraMergeForm, counts: Sequence[int | None]) -> list[FormProblem]:
    problems: list[FormProblem] = []
    for index, row in enumerate(form.loras):
        count = _count_of(counts, index)
        unusable = file_of_row_problems(row, index, count)
        problems.extend(unusable)
        if count is not None and not unusable:
            problems.extend(strength_problems(row, index))
            problems.extend(generation_problems(row, index, count))
    return problems


def _lora_problems(
    form: LoraMergeForm, counts: Sequence[int | None], facts: Sequence[FileFacts | None]
) -> list[FormProblem]:
    if not form.loras:
        return [FormProblem("loras", t("Add at least one LoRA to merge."))]
    if len(form.loras) > MAX_LORAS:
        return [
            FormProblem(
                "loras",
                t(
                    "{count} LoRAs are in the list, but a merge takes at most {maximum}. "
                    "Remove some, or merge them in two steps.",
                    count=len(form.loras),
                    maximum=MAX_LORAS,
                ),
            )
        ]
    made_for = made_for_list(form.loras, counts, facts)
    return [
        *_row_problems(form, counts),
        *_zero_strength_problems(form),
        *weights_problems(form.loras, made_for, target_blocks(made_for), "merge"),
    ]


def _rank_problems(form: LoraMergeForm) -> list[FormProblem]:
    """The choices of the form, and for the svd mode its rank and rank rule."""
    try:
        check_choices(form)
        if form.mode == SVD_MODE:
            rank_options(form)
    except InvalidLoraMergeForm as problem:
        return [FormProblem(problem.field, str(problem))]
    return []


def _parsed_strength(row: BakeLoraRow) -> float | None:
    """The strength typed in a row (1 when empty), or None when it is not a number: a bad
    strength is told on its own field, not here."""
    try:
        value = parse_strength(row.strength, "strength", 1)
    except InvalidBakeForm:
        return None
    return DEFAULT_STRENGTH if value is None else value


def _strength_is_zero(row: BakeLoraRow) -> bool:
    return _parsed_strength(row) == 0


def _zero_strength_problems(form: LoraMergeForm) -> list[FormProblem]:
    """Every strength is 0: nothing is left to merge, and the command refuses it. Only said when
    every strength is a number."""
    values = [_parsed_strength(row) for row in form.loras]
    if not values or any(value != 0 for value in values):
        return []
    text = t(
        "Every strength is 0, so nothing is left to merge. Give at least one LoRA a strength "
        "other than 0."
    )
    return [FormProblem("lora-0-strength", text)]


def _text_encoder_problems(
    form: LoraMergeForm, facts: Sequence[FileFacts | None]
) -> list[FormProblem]:
    """The PEFT format has no place for a text encoder part: the command refuses that."""
    if form.file_format != "peft" or form.no_te:
        return []
    numbers = [
        number
        for number, (row, fact) in enumerate(zip(form.loras, facts, strict=False), start=1)
        if fact is not None and fact.has_text_encoder and not _strength_is_zero(row)
    ]
    if not numbers:
        return []
    text = t(
        "The PEFT format cannot hold a text encoder part, and these LoRAs have one: {names}. "
        'Choose the kohya format, or tick "Leave the text encoder part out" (both fields are '
        "in Advanced mode).",
        names=names_of(numbers),
    )
    return [FormProblem("format", text)]


def validate_form(
    form: LoraMergeForm, counts: Sequence[int | None], facts: Sequence[FileFacts | None]
) -> tuple[FormProblem, ...]:
    """The problems of `form`, in the order of the page; empty when it can be run.
    `counts` is the smallest generation of each LoRA row (None: not known) and `facts` what the
    header of each file says (None: not known)."""
    sources = [Path(row.path.strip()) for row in form.loras if row.path.strip()]
    return (
        *_lora_problems(form, counts, facts),
        *_rank_problems(form),
        *_text_encoder_problems(form, facts),
        *output_problems(form.out, sources),
    )


def duplicate_notes(form: LoraMergeForm) -> tuple[str, ...]:
    """A note for each LoRA file that is in the list more than once: allowed, not a problem."""
    return duplicate_row_notes(form.loras)


def generation_notes(
    form: LoraMergeForm, counts: Sequence[int | None], facts: Sequence[FileFacts | None]
) -> tuple[str, ...]:
    """A note when the LoRAs are made for different generations: where the merge ends and what
    that means for the weights (allowed, not a problem)."""
    made_for = made_for_list(form.loras, counts, facts)
    target = target_blocks(made_for)
    if target is None or all(blocks == target for blocks in made_for):
        return ()
    return (
        t(
            "The LoRAs are made for different generations, so the merge ends in {target} blocks "
            "(the largest, decided by LoRA {number}). The LoRAs made for fewer blocks are moved "
            "to {target} blocks in memory with the mapping of the Convert and remap page; the "
            "mapping is certain, but how well such a LoRA works on the larger model is to verify "
            "on Anima. The block weights of every LoRA are written for {target} blocks.",
            target=target,
            number=deciding_number(made_for, target),
        ),
    )
