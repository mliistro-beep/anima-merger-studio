"""The Resize LoRA form as plain values, and the command it stands for (no Qt).

`LoraResizeForm` holds what the page shows, as text where the user types (a rank is read when the
command is made, so a half-typed number is never lost). `lora_resize_args` turns the form into the
arguments of `anima-merger lora-resize` (`--check` for a check) with `jobs.spec.job_args`: paths
made absolute, `--option=value`, the LoRA after `--`. The rules are those of the command:

- the fixed rank method needs `--rank`; every other method takes `--rank` only as the most a module
  may get (without it, the largest rank in the file), and needs `--rank-param`;
- `--rank-param` is written only with a method that takes it (the command refuses it with fixed):
  a value kept in the form for another method is not sent;
- `--csv` is sent only with a start. The command would write the table after the scan of a check
  too, but a check of the page writes nothing (as on every other page), so repeating it with
  another rank never meets a table name that is already taken.

The page checks the form first with `lora_resize_validation.validate_form`; `lora_resize_args`
still refuses what it cannot write. The rank and its rule are read by `rank_numbers`, shared with
the Merge LoRA form.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS
from anima_merger.cli_lora_resize_parser import RESIZE_METADATA_MODES
from anima_merger.cli_parsers import KEEP_PRECISION, LORA_FORMATS
from anima_merger.cli_rank_options import FIXED_METHOD, RANK_METHODS
from anima_merger.core.arch import GENERATIONS
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.i18n import t
from anima_merger.jobs.spec import JobOption, JobSpec, job_args
from anima_merger.viewmodel.bake_form import MAX_NUMBER_DIGITS
from anima_merger.viewmodel.listing import or_list
from anima_merger.viewmodel.lora_choices import InvalidChoice
from anima_merger.viewmodel.lora_choices import check_choice as shared_check_choice
from anima_merger.viewmodel.rank_numbers import (
    InvalidRankValue,
    check_rank_method,
    parse_rank_param_text,
    parse_rank_text,
    rank_param_problem,
)

AUTOMATIC: Final = ""  # the generation the command works out itself
METADATA_MODES: Final = RESIZE_METADATA_MODES
DEFAULT_METADATA: Final = METADATA_MODES[0]
DEFAULT_FORMAT: Final = LORA_FORMATS[0]
PRECISIONS: Final = LORA_PRECISIONS
MAX_PARAM_CHARS: Final = 32  # a longer text is never a number of a rank method

__all__ = [
    "AUTOMATIC",
    "DEFAULT_FORMAT",
    "DEFAULT_METADATA",
    "FIXED_METHOD",
    "KEEP_PRECISION",
    "LORA_FORMATS",
    "MAX_PARAM_CHARS",
    "METADATA_MODES",
    "PRECISIONS",
    "RANK_METHODS",
    "InvalidLoraResizeForm",
    "LoraResizeForm",
    "check_choice",
    "check_choices",
    "lora_resize_args",
    "lora_resize_csv",
    "lora_resize_job",
    "lora_resize_target",
    "parse_made_for",
    "rank_options",
]


class InvalidLoraResizeForm(AnimaMergerError):
    """A value of the form that cannot be written as an option; the message says what to do.
    `field` names the field of the page it is about."""

    def __init__(self, message: str, field: str = "form") -> None:
        super().__init__(message)
        self.field = field


@dataclass(frozen=True)
class LoraResizeForm:
    lora: str = ""
    rank: str = ""
    rank_method: str = FIXED_METHOD
    rank_param: str = ""
    source_blocks: str = AUTOMATIC
    no_te: bool = False
    metadata: str = DEFAULT_METADATA
    file_format: str = DEFAULT_FORMAT
    precision: str = KEEP_PRECISION
    no_hash: bool = False
    csv: str = ""
    out: str = ""


def _absolute(text: str) -> Path | None:
    stripped = text.strip()
    return Path(os.path.abspath(stripped)) if stripped else None


def lora_resize_target(form: LoraResizeForm) -> Path | None:
    """The output file as the command gets it: absolute, taken now, or None when none is given."""
    return _absolute(form.out)


def lora_resize_csv(form: LoraResizeForm) -> Path | None:
    """The table file as the command gets it, or None when none is asked for."""
    return _absolute(form.csv)


def parse_made_for(text: str) -> int | None:
    """The generation typed (28, 40 or 52), or None for Automatic."""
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
    raise InvalidLoraResizeForm(
        t(
            "The generation the LoRA was made for (field Made for, in Advanced mode) must be "
            "{sizes} blocks, or Automatic, and {value} is not. Choose one from the list",
            sizes=or_list(list(GENERATIONS)),
            value=short_text(stripped),
        ),
        "source-blocks",
    )


def check_choice(value: str, choices: tuple[str, ...], field: str) -> None:
    """Refuse a `value` of `field` (metadata, format or precision) that is not in `choices`."""
    try:
        shared_check_choice(value, choices, field)
    except InvalidChoice as problem:
        raise InvalidLoraResizeForm(str(problem), problem.field) from problem


def check_choices(form: LoraResizeForm) -> None:
    """Refuse a metadata mode, format or precision that is not one of the command's."""
    check_choice(form.metadata, METADATA_MODES, "metadata")
    check_choice(form.file_format, LORA_FORMATS, "format")
    check_choice(form.precision, (KEEP_PRECISION, *PRECISIONS), "precision")


def _rank_error(problem: InvalidRankValue) -> InvalidLoraResizeForm:
    return InvalidLoraResizeForm(str(problem), problem.field)


def _fixed_needs_a_rank() -> str:
    return t(
        "The fixed rank method needs a rank. Type the rank every module gets, a whole number "
        "from 1 to {maximum} (for example 16), or choose a rank method that follows each "
        "module (in Advanced mode)",
        maximum=MAX_LORA_RANK,
    )


def rank_options(form: LoraResizeForm) -> list[JobOption]:
    """`--rank` and the rank rule. The rank is needed with the fixed method only; with another
    method it is the most a module may get, and an empty field leaves it out."""
    try:
        check_rank_method(form.rank_method)
        options: list[JobOption] = []
        fixed = form.rank_method == FIXED_METHOD
        if fixed or form.rank.strip():
            options.append(("--rank", str(parse_rank_text(form.rank, _fixed_needs_a_rank()))))
        if fixed:
            return options
        options.append(("--rank-method", form.rank_method))
        param = parse_rank_param_text(form.rank_param, max_chars=MAX_PARAM_CHARS)
    except InvalidRankValue as problem:
        raise _rank_error(problem) from problem
    problem_text = rank_param_problem(form.rank_method, param)
    if problem_text is not None:
        raise InvalidLoraResizeForm(problem_text, "rank-param")
    options.append(("--rank-param", repr(param)))
    return options


def _output_options(form: LoraResizeForm) -> list[JobOption]:
    options: list[JobOption] = []
    blocks = parse_made_for(form.source_blocks)
    if blocks is not None:
        options.append(("--source-blocks", str(blocks)))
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


def lora_resize_args(form: LoraResizeForm, *, check: bool = False) -> tuple[str, ...]:
    """The arguments of the `lora-resize` job for `form` (`--check`: read the factors, report,
    and write nothing: the table is left out)."""
    lora = _absolute(form.lora)
    if lora is None:
        raise InvalidLoraResizeForm(t("There is no LoRA to resize. Choose its file"), "lora")
    target = lora_resize_target(form)
    if target is None:
        raise InvalidLoraResizeForm(
            t("There is no output file. Choose where to save the resized LoRA"), "out"
        )
    check_choices(form)
    options: list[JobOption] = [("--out", str(target))]
    options.extend(rank_options(form))
    options.extend(_output_options(form))
    table = lora_resize_csv(form)
    if table is not None and not check:
        options.append(("--csv", str(table)))
    if check:
        options.append("--check")
    return job_args("lora-resize", options=options, positionals=[lora])


def lora_resize_job(form: LoraResizeForm, *, check: bool = False) -> JobSpec:
    """The job to queue: its label for the Queue page and the arguments of `lora_resize_args`."""
    args = lora_resize_args(form, check=check)
    name = Path(form.out.strip()).name
    label = (
        t("Check the LoRA resize into {name}", name=name)
        if check
        else t("Resize LoRA into {name}", name=name)
    )
    return JobSpec(label, args)
