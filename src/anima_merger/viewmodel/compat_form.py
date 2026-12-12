"""The Compatibility form (the LoRAs used together) as plain values, and its checks (no Qt).

`CompatForm` holds what the page shows: the rows of the LoRAs (`BakeLoraRow`, the same as the
Merge LoRA page's: file, strength, block weights, generation) and the base checkpoint, which is
optional. `validate_form` returns the problems in plain words, each with its field: 2 to 8 LoRAs,
each row usable, the block weights written for the generation the LoRAs are measured on (the
largest among them, as `compat` and `lora-merge` decide), and a base of that same generation.
What needs the tensors (other model sizes, shapes the base does not have) is left to the check.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from anima_merger.core.compat_request import MAX_COMPAT_LORAS, MIN_COMPAT_LORAS
from anima_merger.i18n import t
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.form_checks import FormProblem, file_problems
from anima_merger.viewmodel.hidden_note import hidden_note_text
from anima_merger.viewmodel.lora_merge_generations import (
    deciding_number,
    made_for_list,
    target_blocks,
)
from anima_merger.viewmodel.lora_row_checks import (
    duplicate_row_notes,
    file_of_row_problems,
    hidden_row_changes,
    strength_problems,
)
from anima_merger.viewmodel.lora_target_checks import generation_problems, weights_problems
from anima_merger.viewmodel.model_summary import FileFacts

MAX_LORAS: Final = MAX_COMPAT_LORAS
MIN_LORAS: Final = MIN_COMPAT_LORAS


class CompatMode(StrEnum):
    """The two modes of the page: LoRAs used together, or the epochs of one LoRA."""

    LORAS = "loras"
    EPOCHS = "epochs"


@dataclass(frozen=True)
class CompatForm:
    loras: tuple[BakeLoraRow, ...] = ()
    base: str = ""


def _count_of(counts: Sequence[int | None], index: int) -> int | None:
    return counts[index] if index < len(counts) else None


def _number_problems(form: CompatForm) -> list[FormProblem]:
    count = len(form.loras)
    if count < MIN_LORAS:
        text = t(
            "Add at least {minimum} LoRAs: the check measures them against each other.",
            minimum=MIN_LORAS,
        )
        return [FormProblem("loras", text)]
    if count > MAX_LORAS:
        text = t(
            "{count} LoRAs are in the list, but a check takes at most {maximum}: the pairs grow "
            "with the square of the number. Remove some, or check them in smaller groups.",
            count=count,
            maximum=MAX_LORAS,
        )
        return [FormProblem("loras", text)]
    return []


def _row_problems(form: CompatForm, counts: Sequence[int | None]) -> list[FormProblem]:
    problems: list[FormProblem] = []
    for index, row in enumerate(form.loras):
        count = _count_of(counts, index)
        unusable = file_of_row_problems(row, index, count)
        problems.extend(unusable)
        if count is not None and not unusable:
            problems.extend(strength_problems(row, index))
            problems.extend(generation_problems(row, index, count))
    return problems


def base_problems(base: str, base_count: int | None, target: int | None) -> list[FormProblem]:
    """The base checkpoint typed (`base`, optional): usable, and of the generation `target` the
    LoRAs are measured on (None: not known yet). Shared with the epochs form."""
    text = base.strip()
    if not text:
        return []
    found = file_problems(
        "base",
        text,
        base_count,
        unusable=lambda problem: t("The base checkpoint: {problem}", problem=problem),
        not_ready=t(
            "The base checkpoint cannot be used yet. If its file is still being read, wait a "
            "moment; otherwise read the message under the field, choose another checkpoint, or "
            "leave the field empty."
        ),
    )
    if found or base_count is None or target is None or base_count == target:
        return found
    return [
        FormProblem(
            "base",
            t(
                "The base checkpoint has {found} blocks, but the LoRAs are measured on {target} "
                "blocks. Choose the checkpoint of that generation (the one the LoRAs were "
                "trained on), or leave the field empty.",
                found=base_count,
                target=target,
            ),
        )
    ]


def validate_form(
    form: CompatForm,
    counts: Sequence[int | None],
    facts: Sequence[FileFacts | None],
    base_count: int | None,
) -> tuple[FormProblem, ...]:
    """The problems of `form`, in the order of the page; empty when it can be run. `counts` is
    the smallest generation of each LoRA row and `facts` what its header says (None: not
    known); `base_count` is the block count of the base checkpoint (None: not known)."""
    made_for = made_for_list(form.loras, counts, facts)
    target = target_blocks(made_for)
    return (
        *_number_problems(form),
        *_row_problems(form, counts),
        *weights_problems(form.loras, made_for, target, "measure"),
        *base_problems(form.base, base_count, target),
    )


def duplicate_notes(form: CompatForm) -> tuple[str, ...]:
    """A note for each LoRA file that is in the list more than once: allowed, not a problem."""
    return duplicate_row_notes(form.loras)


def generation_notes(
    form: CompatForm, counts: Sequence[int | None], facts: Sequence[FileFacts | None]
) -> tuple[str, ...]:
    """A note when the LoRAs are made for different generations: where they are measured and
    what that means for the weights (allowed, not a problem)."""
    made_for = made_for_list(form.loras, counts, facts)
    target = target_blocks(made_for)
    if target is None or all(blocks == target for blocks in made_for):
        return ()
    return (
        t(
            "The LoRAs are made for different generations, so they are measured on {target} "
            "blocks (the largest, decided by LoRA {number}). The LoRAs made for fewer blocks are "
            "moved to {target} blocks in memory with the mapping of the Convert and remap page; "
            "the mapping is certain, but how well such a LoRA works on the larger model is to "
            "verify on Anima. The block weights of every LoRA are written for {target} blocks.",
            target=target,
            number=deciding_number(made_for, target),
        ),
    )


def hidden_note(form: CompatForm) -> str:
    """The note for Simple mode: the block weights and generations it hides, or ""."""
    return hidden_note_text(hidden_row_changes(form.loras))
