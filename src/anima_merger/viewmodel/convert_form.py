"""The Convert form as plain values, and the command it stands for (no Qt).

One page runs four jobs on one file, chosen by the operation: the precision, the format of a LoRA
or the key prefix of a checkpoint (`anima-merger convert`), or the move of a LoRA to a larger
generation (`anima-merger remap`). `ConvertForm` keeps the value of every operation, so switching
the operation never loses what was chosen for another one; only the values of the chosen
operation reach the command. `convert_args` turns the form into the arguments with
`jobs.spec.job_args`: paths made absolute, `--option=value`, the file after `--`. The page checks
the form first with `convert_validation.validate_form`; `convert_args` still refuses what it
cannot write.
"""

import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

from anima_merger.core.arch import GENERATIONS, PREFIXES
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.jobs.spec import JobOption, JobSpec, job_args
from anima_merger.viewmodel.merge_form import PRECISIONS

LORA_FORMATS: Final = ("kohya", "peft")
TARGET_BLOCKS: Final = tuple(GENERATIONS)
MADE_FOR: Final = "The generation the LoRA was made for"
TARGET_GENERATION: Final = "The target generation"
AUTOMATIC: Final = ""  # the source generation of a remap that the command works out itself

__all__ = [
    "AUTOMATIC",
    "LORA_FORMATS",
    "MADE_FOR",
    "PRECISIONS",
    "PREFIXES",
    "TARGET_BLOCKS",
    "TARGET_GENERATION",
    "ConvertForm",
    "ConvertOperation",
    "InvalidConvertForm",
    "convert_args",
    "convert_job",
    "convert_target",
    "parse_generation",
]


class ConvertOperation(StrEnum):
    PRECISION = "precision"
    LORA_FORMAT = "format"
    PREFIX = "prefix"
    REMAP = "remap"


class InvalidConvertForm(AnimaMergerError):
    """A value of the form that cannot be written as an option; the message says what to do.
    `field` names the field of the page it is about."""

    def __init__(self, message: str, field: str = "form") -> None:
        super().__init__(message)
        self.field = field


@dataclass(frozen=True)
class ConvertForm:
    file: str = ""
    operation: ConvertOperation = ConvertOperation.PRECISION
    precision: str = "bf16"
    lora_format: str = "peft"
    prefix: str = PREFIXES[0]
    target_blocks: str = "40"
    source_blocks: str = AUTOMATIC
    out: str = ""


def _known(counts: tuple[int, ...]) -> str:
    names = [str(count) for count in counts]
    return f"{', '.join(names[:-1])} or {names[-1]}"


def parse_generation(text: str, field: str, what: str, *, automatic_ok: bool) -> int | None:
    """The generation typed (28, 40 or 52), or None for Automatic when `automatic_ok`."""
    stripped = text.strip()
    if not stripped and automatic_ok:
        return None
    if stripped.isascii() and stripped.isdigit() and int(stripped) in GENERATIONS:
        return int(stripped)
    options = f"{_known(TARGET_BLOCKS)} blocks" + (", or Automatic" if automatic_ok else "")
    raise InvalidConvertForm(
        f"{what} must be {options}, and {short_text(stripped)} is not. Choose one from the list",
        field,
    )


def convert_target(form: ConvertForm) -> Path | None:
    """The output file as the command gets it: absolute, taken now, or None when none is given."""
    out = form.out.strip()
    return Path(os.path.abspath(out)) if out else None


def _choice(value: str, allowed: tuple[str, ...], field: str, what: str) -> str:
    if value in allowed:
        return value
    raise InvalidConvertForm(
        f"{short_text(value)} is not a {what}. Choose one from the list: {', '.join(allowed)}",
        field,
    )


def _remap_options(form: ConvertForm) -> list[JobOption]:
    blocks = parse_generation(form.target_blocks, "blocks", TARGET_GENERATION, automatic_ok=False)
    options: list[JobOption] = [("--blocks", str(blocks))]
    source = parse_generation(
        form.source_blocks,
        "source-blocks",
        "The generation the LoRA was made for",
        automatic_ok=True,
    )
    if source is not None:
        options.append(("--source-blocks", str(source)))
    return options


def _operation_option(form: ConvertForm) -> list[JobOption]:
    if form.operation is ConvertOperation.PRECISION:
        return [("--precision", _choice(form.precision, PRECISIONS, "precision", "precision"))]
    if form.operation is ConvertOperation.LORA_FORMAT:
        return [("--format", _choice(form.lora_format, LORA_FORMATS, "format", "LoRA format"))]
    if form.operation is ConvertOperation.PREFIX:
        return [("--prefix", _choice(form.prefix, PREFIXES, "prefix", "key prefix"))]
    return _remap_options(form)


def convert_args(form: ConvertForm) -> tuple[str, ...]:
    """The arguments of the `convert` or `remap` job for `form`."""
    file = form.file.strip()
    if not file:
        raise InvalidConvertForm("There is no file. Choose the file to work on", "file")
    target = convert_target(form)
    if target is None:
        raise InvalidConvertForm(
            "There is no output file. Choose where to save the new file", "out"
        )
    options: list[JobOption] = [("--out", str(target)), *_operation_option(form)]
    command = "remap" if form.operation is ConvertOperation.REMAP else "convert"
    return job_args(command, options=options, positionals=[Path(file)])


_LABELS: Final = {
    ConvertOperation.PRECISION: "Change the precision",
    ConvertOperation.LORA_FORMAT: "Change the LoRA format",
    ConvertOperation.PREFIX: "Change the key prefix",
    ConvertOperation.REMAP: "Remap a LoRA to a larger generation",
}


def operation_label(operation: ConvertOperation) -> str:
    """The words of the operation, as the page lists it."""
    return _LABELS[operation]


def _job_label(form: ConvertForm, name: str) -> str:
    if form.operation is ConvertOperation.PRECISION:
        return f"Convert {name} to {form.precision}"
    if form.operation is ConvertOperation.LORA_FORMAT:
        return f"Convert {name} to the {form.lora_format} format"
    if form.operation is ConvertOperation.PREFIX:
        return f"Change the key prefix of {name} to {form.prefix}"
    return f"Remap {name} to {form.target_blocks} blocks"


def convert_job(form: ConvertForm) -> JobSpec:
    """The job to queue: its label for the Queue page and the arguments of `convert_args`."""
    args = convert_args(form)
    return JobSpec(_job_label(form, Path(form.file.strip()).name), args)
