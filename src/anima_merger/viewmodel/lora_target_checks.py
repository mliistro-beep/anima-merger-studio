"""The checks of the LoRA rows that depend on the generation they end in (no Qt).

Shared by the Merge LoRA form and the Compatibility form: both put every LoRA on the largest
generation among them (`lora_merge_generations`), so the block weights of every row are written
for that generation, and a text that fits only the generation of its own LoRA says which LoRA
decided it. `ends_in` says what ends there in the words of the page: the merge, or the measure.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import short_text
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_text import parse_weights
from anima_merger.i18n import t
from anima_merger.viewmodel.bake_form import BakeLoraRow, weights_is_default
from anima_merger.viewmodel.form_checks import FormProblem, capital
from anima_merger.viewmodel.lora_merge_generations import deciding_number
from anima_merger.viewmodel.lora_row_checks import below_floor_text, source_blocks_problems

type EndsIn = Literal["merge", "measure"]


def generation_problems(row: BakeLoraRow, index: int, count: int) -> list[FormProblem]:
    """The generation chosen in a row: not a generation, or below what the file holds."""
    chosen, problems = source_blocks_problems(row, index)
    if chosen is not None and chosen < count:
        field = f"lora-{index}-source-blocks"
        return [FormProblem(field, below_floor_text(index + 1, count, chosen))]
    return problems


def _fits(text: str, generation: int) -> bool:
    try:
        parse_weights(build_profile(GENERATIONS[generation]), text)
    except WeightsError:
        return False
    return True


def _decided_text(
    number: int, sentence: str, target: int, decider: int, name: str, ends_in: EndsIn
) -> str:
    if ends_in == "merge":
        return t(
            "LoRA {number}, weights: {problem}. The merge ends in {target} blocks because of "
            "LoRA {decider} ({name}), so the weights must be written for {target} blocks.",
            number=number,
            problem=sentence,
            target=target,
            decider=decider,
            name=name,
        )
    return t(
        "LoRA {number}, weights: {problem}. The LoRAs are measured on {target} blocks because "
        "of LoRA {decider} ({name}), so the weights must be written for {target} blocks.",
        number=number,
        problem=sentence,
        target=target,
        decider=decider,
        name=name,
    )


def _weights_problem(
    loras: Sequence[BakeLoraRow],
    index: int,
    made_for: Sequence[int | None],
    target: int,
    ends_in: EndsIn,
) -> FormProblem | None:
    """The problem of the weights of a row against the generation the LoRAs end in."""
    row, number = loras[index], index + 1
    try:
        parse_weights(build_profile(GENERATIONS[target]), row.weights)
    except WeightsError as problem:
        sentence = capital(str(problem)).rstrip(".")
        own = made_for[index]
        field = f"lora-{index}-weights"
        if own is None or own == target or not _fits(row.weights, own):
            text = t("LoRA {number}, weights: {problem}", number=number, problem=sentence)
            return FormProblem(field, text)
        decider = deciding_number(made_for, target)
        name = short_text(Path(loras[decider - 1].path).name)
        return FormProblem(field, _decided_text(number, sentence, target, decider, name, ends_in))
    return None


def weights_problems(
    loras: Sequence[BakeLoraRow],
    made_for: Sequence[int | None],
    target: int | None,
    ends_in: EndsIn,
) -> list[FormProblem]:
    """The weights of every row, once the LoRAs have a target (every file is known)."""
    if target is None:
        return []
    found = [
        _weights_problem(loras, index, made_for, target, ends_in)
        for index, row in enumerate(loras)
        if not weights_is_default(row.weights)
    ]
    return [problem for problem in found if problem is not None]
