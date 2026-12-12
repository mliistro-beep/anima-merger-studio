"""The Extract LoRA form as plain values, and the command it stands for (no Qt).

`LoraExtractForm` holds what the page shows, as text where the user types (a rank is read when the
command is made, so a half-typed number is never lost). `lora_extract_args` turns the form into
the arguments of `anima-merger extract` (`--check` for a check) with `jobs.spec.job_args`: paths
made absolute, `--option=value`; the two checkpoints are named options (`--base`, `--tuned`), not
positionals, as in the command, so that they can never be swapped by their order. The rules are
those of the command:

- the rank is optional with every method: empty, the command uses its default (32), as the rank
  of every module (fixed) or as the most a module may get (sv_ratio, sv_fro);
- only fixed, sv_ratio and sv_fro can be used: sv_cumulative and sv_knee need every singular
  value of a module, which an extraction at a low rank never has (`method_choices` says why);
- `--rank-param` is written only with a method that takes it (the command refuses it with fixed):
  a value kept in the form for another method is not sent;
- `--csv` is sent only with a start: the command refuses it with `--check`, which reads the
  headers only.

The page checks the form first with `lora_extract_validation.validate_form`;
`lora_extract_args` still refuses what it cannot write. The rank and its rule are read by
`rank_numbers`, shared with the other LoRA forms.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.cli_extract_parser import DEFAULT_RANK, EXTRACT_METHODS, INCLUDE_GROUPS
from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS
from anima_merger.cli_parsers import KEEP_PRECISION, LORA_FORMATS
from anima_merger.cli_rank_options import FIXED_METHOD, RANK_METHODS
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobOption, JobSpec, job_args
from anima_merger.viewmodel.convert_choices import Choice
from anima_merger.viewmodel.listing import or_list
from anima_merger.viewmodel.lora_choices import InvalidChoice
from anima_merger.viewmodel.lora_choices import check_choice as shared_check_choice
from anima_merger.viewmodel.rank_numbers import (
    InvalidRankValue,
    parse_rank_param_text,
    parse_rank_text,
    rank_param_problem,
)

DEFAULT_FORMAT: Final = LORA_FORMATS[0]
PRECISIONS: Final = LORA_PRECISIONS
MAX_PARAM_CHARS: Final = 32  # a longer text is never a number of a rank method

__all__ = [
    "DEFAULT_FORMAT",
    "DEFAULT_RANK",
    "EXTRACT_METHODS",
    "FIXED_METHOD",
    "INCLUDE_GROUPS",
    "KEEP_PRECISION",
    "LORA_FORMATS",
    "MAX_PARAM_CHARS",
    "PRECISIONS",
    "RANK_METHODS",
    "InvalidLoraExtractForm",
    "LoraExtractForm",
    "check_choices",
    "check_method",
    "lora_extract_args",
    "lora_extract_csv",
    "lora_extract_job",
    "lora_extract_target",
    "method_choices",
    "rank_options",
]

_WHOLE_SPECTRUM: Final = N_(
    "{method} cannot be used to extract: it needs every singular value of each module, and an "
    "extraction at a low rank never has them. Extract at a high rank (for example 128) and then "
    "use the Resize LoRA page with {method}, which computes it exactly. Here you can use fixed, "
    "sv_ratio or sv_fro (in Advanced mode)"
)


class InvalidLoraExtractForm(AnimaMergerError):
    """A value of the form that cannot be written as an option; the message says what to do.
    `field` names the field of the page it is about."""

    def __init__(self, message: str, field: str = "form") -> None:
        super().__init__(message)
        self.field = field


@dataclass(frozen=True)
class LoraExtractForm:
    base: str = ""
    tuned: str = ""
    rank: str = ""
    rank_method: str = FIXED_METHOD
    rank_param: str = ""
    adaln: bool = False
    llm_adapter: bool = False
    file_format: str = DEFAULT_FORMAT
    precision: str = KEEP_PRECISION
    no_hash: bool = False
    csv: str = ""
    out: str = ""

    def include(self) -> tuple[str, ...]:
        """The groups added to attention and MLP, in the order of the command."""
        chosen = {"adaln": self.adaln, "llm_adapter": self.llm_adapter}
        return tuple(group for group in INCLUDE_GROUPS if chosen[group])


def _absolute(text: str) -> Path | None:
    stripped = text.strip()
    return Path(os.path.abspath(stripped)) if stripped else None


def lora_extract_target(form: LoraExtractForm) -> Path | None:
    """The output file as the command gets it: absolute, taken now, or None when none is given."""
    return _absolute(form.out)


def lora_extract_csv(form: LoraExtractForm) -> Path | None:
    """The table file as the command gets it, or None when none is asked for."""
    return _absolute(form.csv)


def method_choices() -> tuple[Choice, ...]:
    """Every rank method; the two that need the whole spectrum are off, with the reason."""
    return tuple(
        Choice(method)
        if method in EXTRACT_METHODS
        else Choice(method, allowed=False, reason=t(_WHOLE_SPECTRUM, method=method) + ".")
        for method in RANK_METHODS
    )


def check_method(method: str) -> None:
    """Refuse a rank method that the extraction cannot use, saying what to do instead."""
    if method in EXTRACT_METHODS:
        return
    if method in RANK_METHODS:
        raise InvalidLoraExtractForm(t(_WHOLE_SPECTRUM, method=method), "rank-method")
    raise InvalidLoraExtractForm(
        t(
            "{value} is not a rank method. Choose one from the list: {choices} (in Advanced mode)",
            value=short_text(method),
            choices=or_list(EXTRACT_METHODS),
        ),
        "rank-method",
    )


def check_choice(value: str, choices: tuple[str, ...], field: str) -> None:
    """Refuse a `value` of `field` (format or precision) that is not in `choices`."""
    try:
        shared_check_choice(value, choices, field)
    except InvalidChoice as problem:
        raise InvalidLoraExtractForm(str(problem), problem.field) from problem


def check_choices(form: LoraExtractForm) -> None:
    """Refuse a format or precision that is not one of the command's."""
    check_choice(form.file_format, LORA_FORMATS, "format")
    check_choice(form.precision, (KEEP_PRECISION, *PRECISIONS), "precision")


def rank_options(form: LoraExtractForm) -> list[JobOption]:
    """`--rank` and the rank rule. The rank is optional with every method (the command then
    uses its default); with a method other than fixed it is the most a module may get."""
    check_method(form.rank_method)
    options: list[JobOption] = []
    try:
        if form.rank.strip():
            options.append(("--rank", str(parse_rank_text(form.rank, ""))))
        if form.rank_method == FIXED_METHOD:
            return options
        options.append(("--rank-method", form.rank_method))
        param = parse_rank_param_text(form.rank_param, max_chars=MAX_PARAM_CHARS)
    except InvalidRankValue as problem:
        raise InvalidLoraExtractForm(str(problem), problem.field) from problem
    problem_text = rank_param_problem(form.rank_method, param)
    if problem_text is not None:
        raise InvalidLoraExtractForm(problem_text, "rank-param")
    options.append(("--rank-param", repr(param)))
    return options


def _output_options(form: LoraExtractForm) -> list[JobOption]:
    options: list[JobOption] = []
    groups = form.include()
    if groups:
        options.append(("--include", ",".join(groups)))
    if form.file_format != DEFAULT_FORMAT:
        options.append(("--format", form.file_format))
    if form.precision != KEEP_PRECISION:
        options.append(("--precision", form.precision))
    if form.no_hash:
        options.append("--no-hash")
    return options


def lora_extract_args(form: LoraExtractForm, *, check: bool = False) -> tuple[str, ...]:
    """The arguments of the `extract` job for `form` (`--check`: read the headers, report, and
    write nothing: the table is left out)."""
    base = _absolute(form.base)
    if base is None:
        raise InvalidLoraExtractForm(
            t("There is no base checkpoint. Choose the model you start from"), "base"
        )
    tuned = _absolute(form.tuned)
    if tuned is None:
        raise InvalidLoraExtractForm(
            t("There is no tuned checkpoint. Choose the model trained or merged from the base"),
            "tuned",
        )
    target = lora_extract_target(form)
    if target is None:
        raise InvalidLoraExtractForm(
            t("There is no output file. Choose where to save the extracted LoRA"), "out"
        )
    check_choices(form)
    options: list[JobOption] = [
        ("--base", str(base)),
        ("--tuned", str(tuned)),
        ("--out", str(target)),
    ]
    options.extend(rank_options(form))
    options.extend(_output_options(form))
    table = lora_extract_csv(form)
    if table is not None and not check:
        options.append(("--csv", str(table)))
    if check:
        options.append("--check")
    return job_args("extract", options=options)


def lora_extract_job(form: LoraExtractForm, *, check: bool = False) -> JobSpec:
    """The job to queue: its label for the Queue page and the arguments of `lora_extract_args`."""
    args = lora_extract_args(form, check=check)
    name = Path(form.out.strip()).name
    label = (
        t("Check the LoRA extraction into {name}", name=name)
        if check
        else t("Extract LoRA into {name}", name=name)
    )
    return JobSpec(label, args)
