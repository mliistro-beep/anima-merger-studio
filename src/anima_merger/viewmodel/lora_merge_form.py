"""The Merge LoRA form as plain values, and the command it stands for (no Qt).

`LoraMergeForm` holds what the page shows, as text where the user types (a rank or a strength is
read when the command is made, so a half-typed number is never lost). The rows of the LoRAs are
`BakeLoraRow` values, the same as the Bake page's, and their group of options (`--lora`, then
only what is not at its default) is the one `bake_form.group_options` writes. `lora_merge_args`
turns the form into the arguments of `anima-merger lora-merge` (`--check` for a check) with
`jobs.spec.job_args`: paths made absolute, `--option=value`, no positional (there is no
checkpoint). The rank, the rank method and its parameter are written only with the `svd` mode,
the only one that takes them; a value kept in the form for another mode is not sent. The page
checks the form first with `lora_merge_validation.validate_form`; `lora_merge_args` still refuses
what it cannot write.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS, MERGE_MODES, METADATA_MODES
from anima_merger.cli_parsers import KEEP_PRECISION, LORA_FORMATS
from anima_merger.cli_rank_options import FIXED_METHOD, RANK_METHODS
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.source_limits import MAX_MERGE_LORAS
from anima_merger.i18n import t
from anima_merger.jobs.spec import JobOption, JobSpec, job_args
from anima_merger.viewmodel.bake_form import (
    BakeLoraRow,
    InvalidBakeForm,
    group_options,
)
from anima_merger.viewmodel.lora_choices import InvalidChoice, check_choice
from anima_merger.viewmodel.rank_numbers import (
    InvalidRankValue,
    check_rank_method,
    parse_rank_param_text,
    parse_rank_text,
    rank_param_problem,
)

MAX_LORAS: Final = MAX_MERGE_LORAS
DEFAULT_MODE: Final = MERGE_MODES[0]
SVD_MODE: Final = "svd"
DEFAULT_METADATA: Final = METADATA_MODES[0]
DEFAULT_FORMAT: Final = LORA_FORMATS[0]
PRECISIONS: Final = LORA_PRECISIONS

__all__ = [
    "DEFAULT_FORMAT",
    "DEFAULT_METADATA",
    "DEFAULT_MODE",
    "FIXED_METHOD",
    "KEEP_PRECISION",
    "LORA_FORMATS",
    "MAX_LORAS",
    "MERGE_MODES",
    "METADATA_MODES",
    "PRECISIONS",
    "RANK_METHODS",
    "SVD_MODE",
    "check_choices",
    "InvalidLoraMergeForm",
    "LoraMergeForm",
    "lora_merge_args",
    "lora_merge_job",
    "lora_merge_target",
    "parse_rank",
    "parse_rank_param",
    "rank_options",
    "rank_param_problem",
]


class InvalidLoraMergeForm(AnimaMergerError):
    """A value of the form that cannot be written as an option; the message says what to do.
    `field` names the field of the page it is about."""

    def __init__(self, message: str, field: str = "form") -> None:
        super().__init__(message)
        self.field = field


@dataclass(frozen=True)
class LoraMergeForm:
    loras: tuple[BakeLoraRow, ...] = ()
    mode: str = DEFAULT_MODE
    rank: str = ""
    rank_method: str = FIXED_METHOD
    rank_param: str = ""
    no_te: bool = False
    metadata: str = DEFAULT_METADATA
    file_format: str = DEFAULT_FORMAT
    precision: str = KEEP_PRECISION
    no_hash: bool = False
    out: str = ""


def _as_merge_error(problem: InvalidRankValue) -> InvalidLoraMergeForm:
    return InvalidLoraMergeForm(str(problem), problem.field)


def parse_rank(text: str) -> int:
    """The rank typed (a whole number from 1 to the most a LoRA holds)."""
    needs_rank = t(
        "The svd mode needs a rank. Type the rank of the merged LoRA, a whole number "
        "from 1 to {maximum} (for example 32), or choose the concat mode",
        maximum=MAX_LORA_RANK,
    )
    try:
        return parse_rank_text(text, needs_rank)
    except InvalidRankValue as problem:
        raise _as_merge_error(problem) from problem


def parse_rank_param(text: str) -> float:
    """The number typed for the rank method, a finite number written with a point."""
    try:
        return parse_rank_param_text(text)
    except InvalidRankValue as problem:
        raise _as_merge_error(problem) from problem


def lora_merge_target(form: LoraMergeForm) -> Path | None:
    """The output file as the command gets it: absolute, taken now, or None when none is given."""
    out = form.out.strip()
    return Path(os.path.abspath(out)) if out else None


def _one_of(value: str, choices: tuple[str, ...], field: str) -> None:
    try:
        check_choice(value, choices, field)
    except InvalidChoice as problem:
        raise InvalidLoraMergeForm(str(problem), problem.field) from problem


def rank_options(form: LoraMergeForm) -> list[JobOption]:
    """`--rank` and the rank rule, for the svd mode."""
    options: list[JobOption] = [("--rank", str(parse_rank(form.rank)))]
    try:
        check_rank_method(form.rank_method)
    except InvalidRankValue as problem:
        raise _as_merge_error(problem) from problem
    if form.rank_method == FIXED_METHOD:
        return options
    options.append(("--rank-method", form.rank_method))
    param = parse_rank_param(form.rank_param)
    wrong = rank_param_problem(form.rank_method, param)
    if wrong is not None:
        raise InvalidLoraMergeForm(wrong, "rank-param")
    options.append(("--rank-param", repr(param)))
    return options


def _group_texts(row: BakeLoraRow, index: int) -> list[JobOption]:
    try:
        return group_options(row, index)
    except InvalidBakeForm as problem:
        raise InvalidLoraMergeForm(str(problem), problem.field) from problem


def check_choices(form: LoraMergeForm) -> None:
    """Refuse a mode, metadata mode, format or precision that is not one of the command's."""
    _one_of(form.mode, MERGE_MODES, "mode")
    _one_of(form.metadata, METADATA_MODES, "metadata")
    _one_of(form.file_format, LORA_FORMATS, "format")
    _one_of(form.precision, (KEEP_PRECISION, *PRECISIONS), "precision")


def _output_options(form: LoraMergeForm) -> list[JobOption]:
    options: list[JobOption] = []
    if form.no_te:
        options.append("--no-te")
    if form.metadata != DEFAULT_METADATA:
        options.append(("--metadata", form.metadata))
    if form.file_format != DEFAULT_FORMAT:
        options.append(("--format", form.file_format))
    if form.precision != KEEP_PRECISION:
        options.append(("--precision", form.precision))
    if form.no_hash:
        options.append("--no-hash")
    return options


def lora_merge_args(form: LoraMergeForm, *, check: bool = False) -> tuple[str, ...]:
    """The arguments of the `lora-merge` job for `form` (`--check`: only the checks)."""
    if not form.loras:
        raise InvalidLoraMergeForm(t("There is no LoRA to merge. Add at least one LoRA"), "loras")
    if len(form.loras) > MAX_LORAS:
        raise InvalidLoraMergeForm(
            t(
                "{count} LoRAs are in the list, but a merge takes at most {maximum}. Remove "
                "some, or merge them in two steps",
                count=len(form.loras),
                maximum=MAX_LORAS,
            ),
            "loras",
        )
    target = lora_merge_target(form)
    if target is None:
        raise InvalidLoraMergeForm(
            t("There is no output file. Choose where to save the merged LoRA"), "out"
        )
    check_choices(form)
    options: list[JobOption] = [("--out", str(target))]
    for index, row in enumerate(form.loras):
        options.extend(_group_texts(row, index))
    if form.mode == SVD_MODE:
        options.append(("--mode", form.mode))
        options.extend(rank_options(form))
    options.extend(_output_options(form))
    if check:
        options.append("--check")
    return job_args("lora-merge", options=options)


def lora_merge_job(form: LoraMergeForm, *, check: bool = False) -> JobSpec:
    """The job to queue: its label for the Queue page and the arguments of `lora_merge_args`."""
    args = lora_merge_args(form, check=check)
    name = Path(form.out.strip()).name
    label = (
        t("Check the LoRA merge into {name}", name=name)
        if check
        else t("Merge LoRAs into {name}", name=name)
    )
    return JobSpec(label, args)
