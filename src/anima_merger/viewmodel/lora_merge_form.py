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

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS, MERGE_MODES, METADATA_MODES
from anima_merger.cli_parsers import KEEP_PRECISION, LORA_FORMATS
from anima_merger.cli_rank_options import FIXED_METHOD, RANK_METHODS, RANK_PARAM_RANGES
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.source_limits import MAX_MERGE_LORAS
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobOption, JobSpec, job_args
from anima_merger.viewmodel.bake_form import (
    MAX_NUMBER_DIGITS,
    BakeLoraRow,
    InvalidBakeForm,
    group_options,
)
from anima_merger.viewmodel.listing import or_list

MAX_LORAS: Final = MAX_MERGE_LORAS
DEFAULT_MODE: Final = MERGE_MODES[0]
SVD_MODE: Final = "svd"
DEFAULT_METADATA: Final = METADATA_MODES[0]
DEFAULT_FORMAT: Final = LORA_FORMATS[0]
PRECISIONS: Final = LORA_PRECISIONS
_PLAIN_NUMBER: Final = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", re.ASCII)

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


def parse_rank(text: str) -> int:
    """The rank typed (a whole number from 1 to the most a LoRA holds)."""
    stripped = text.strip()
    # the length is bounded first: int() refuses a text of thousands of digits
    if (
        stripped.isascii()
        and stripped.isdigit()
        and len(stripped) <= MAX_NUMBER_DIGITS
        and 1 <= int(stripped) <= MAX_LORA_RANK
    ):
        return int(stripped)
    if not stripped:
        raise InvalidLoraMergeForm(
            t(
                "The svd mode needs a rank. Type the rank of the merged LoRA, a whole number "
                "from 1 to {maximum} (for example 32), or choose the concat mode",
                maximum=MAX_LORA_RANK,
            ),
            "rank",
        )
    raise InvalidLoraMergeForm(
        t(
            "The rank must be a whole number from 1 to {maximum}, for example 32. Type a "
            "number like that",
            maximum=MAX_LORA_RANK,
        ),
        "rank",
    )


def parse_rank_param(text: str) -> float:
    """The number typed for the rank method, a finite number written with a point."""
    stripped = text.strip()
    if not stripped:
        raise InvalidLoraMergeForm(
            t(
                "The rank method needs a number. Type it in the field Number of the method, or "
                "choose the fixed rank method (in Advanced mode)"
            ),
            "rank-param",
        )
    if _PLAIN_NUMBER.fullmatch(stripped):
        value = float(stripped)
        if math.isfinite(value):  # a huge exponent gives inf
            return value
    raise InvalidLoraMergeForm(
        t(
            "The number of the rank method must be a number written with a point, such as "
            "0.95. Type a number like that (in Advanced mode)"
        ),
        "rank-param",
    )


_PARAM_TEXTS: Final = {
    "above 1": N_(
        "The number {value} is not valid for {method}: it must be above 1. Type another "
        "number, or choose another rank method (in Advanced mode)"
    ),
    "above 0": N_(
        "The number {value} is not valid for {method}: it must be above 0. Type another "
        "number, or choose another rank method (in Advanced mode)"
    ),
    "above 0 and at most 1": N_(
        "The number {value} is not valid for {method}: it must be above 0 and at most 1. "
        "Type another number, or choose another rank method (in Advanced mode)"
    ),
}


def rank_param_problem(method: str, value: float) -> str | None:
    """Why `value` is not valid for the method (a whole sentence), or None when it is."""
    wanted, test = RANK_PARAM_RANGES[method]
    if test(value):
        return None
    return t(_PARAM_TEXTS[wanted], value=f"{value:g}", method=method)


def lora_merge_target(form: LoraMergeForm) -> Path | None:
    """The output file as the command gets it: absolute, taken now, or None when none is given."""
    out = form.out.strip()
    return Path(os.path.abspath(out)) if out else None


_CHOICE_TEXTS: Final = {
    "mode": N_("{value} is not a mode. Choose one from the list: {choices}"),
    "metadata": N_("{value} is not a metadata mode. Choose one from the list: {choices}"),
    "format": N_("{value} is not a LoRA format. Choose one from the list: {choices}"),
    "precision": N_("{value} is not a precision. Choose one from the list: {choices}"),
    "rank-method": N_(
        "{value} is not a rank method. Choose one from the list: {choices} (in Advanced mode)"
    ),
}


def _one_of(value: str, choices: tuple[str, ...], field: str) -> None:
    if value not in choices:
        raise InvalidLoraMergeForm(
            t(_CHOICE_TEXTS[field], value=short_text(value), choices=or_list(choices)), field
        )


def rank_options(form: LoraMergeForm) -> list[JobOption]:
    """`--rank` and the rank rule, for the svd mode."""
    options: list[JobOption] = [("--rank", str(parse_rank(form.rank)))]
    _one_of(form.rank_method, RANK_METHODS, "rank-method")
    if form.rank_method == FIXED_METHOD:
        return options
    options.append(("--rank-method", form.rank_method))
    param = parse_rank_param(form.rank_param)
    problem = rank_param_problem(form.rank_method, param)
    if problem is not None:
        raise InvalidLoraMergeForm(problem, "rank-param")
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
