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
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobOption, JobSpec, job_args
from anima_merger.viewmodel.listing import or_list
from anima_merger.viewmodel.merge_form import PRECISIONS

LORA_FORMATS: Final = ("kohya", "peft")
TARGET_BLOCKS: Final = tuple(GENERATIONS)
AUTOMATIC: Final = ""  # the source generation of a remap that the command works out itself

__all__ = [
    "AUTOMATIC",
    "LORA_FORMATS",
    "PRECISIONS",
    "PREFIXES",
    "TARGET_BLOCKS",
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


def parse_generation(text: str, field: str, *, automatic_ok: bool) -> int | None:
    """The generation typed (28, 40 or 52), or None for Automatic when `automatic_ok` (the
    generation a LoRA was made for; without it, the target generation of a remap)."""
    stripped = text.strip()
    if not stripped and automatic_ok:
        return None
    if stripped.isascii() and stripped.isdigit() and int(stripped) in GENERATIONS:
        return int(stripped)
    sizes, value = or_list(TARGET_BLOCKS), short_text(stripped)
    if automatic_ok:
        message = t(
            "The generation the LoRA was made for must be {sizes} blocks, or Automatic, and "
            "{value} is not. Choose one from the list",
            sizes=sizes,
            value=value,
        )
    else:
        message = t(
            "The target generation must be {sizes} blocks, and {value} is not. Choose one from "
            "the list",
            sizes=sizes,
            value=value,
        )
    raise InvalidConvertForm(message, field)


def convert_target(form: ConvertForm) -> Path | None:
    """The output file as the command gets it: absolute, taken now, or None when none is given."""
    out = form.out.strip()
    return Path(os.path.abspath(out)) if out else None


_NOT_IN_LIST: Final = {
    "precision": N_("{value} is not a precision. Choose one from the list: {allowed}"),
    "format": N_("{value} is not a LoRA format. Choose one from the list: {allowed}"),
    "prefix": N_("{value} is not a key prefix. Choose one from the list: {allowed}"),
}


def _choice(value: str, allowed: tuple[str, ...], field: str) -> str:
    if value in allowed:
        return value
    raise InvalidConvertForm(
        t(_NOT_IN_LIST[field], value=short_text(value), allowed=", ".join(allowed)), field
    )


def _remap_options(form: ConvertForm) -> list[JobOption]:
    blocks = parse_generation(form.target_blocks, "blocks", automatic_ok=False)
    options: list[JobOption] = [("--blocks", str(blocks))]
    source = parse_generation(form.source_blocks, "source-blocks", automatic_ok=True)
    if source is not None:
        options.append(("--source-blocks", str(source)))
    return options


def _operation_option(form: ConvertForm) -> list[JobOption]:
    if form.operation is ConvertOperation.PRECISION:
        return [("--precision", _choice(form.precision, PRECISIONS, "precision"))]
    if form.operation is ConvertOperation.LORA_FORMAT:
        return [("--format", _choice(form.lora_format, LORA_FORMATS, "format"))]
    if form.operation is ConvertOperation.PREFIX:
        return [("--prefix", _choice(form.prefix, PREFIXES, "prefix"))]
    return _remap_options(form)


def convert_args(form: ConvertForm) -> tuple[str, ...]:
    """The arguments of the `convert` or `remap` job for `form`."""
    file = form.file.strip()
    if not file:
        raise InvalidConvertForm(t("There is no file. Choose the file to work on"), "file")
    target = convert_target(form)
    if target is None:
        raise InvalidConvertForm(
            t("There is no output file. Choose where to save the new file"), "out"
        )
    options: list[JobOption] = [("--out", str(target)), *_operation_option(form)]
    command = "remap" if form.operation is ConvertOperation.REMAP else "convert"
    return job_args(command, options=options, positionals=[Path(file)])


_LABELS: Final = {
    ConvertOperation.PRECISION: N_("Change the precision"),
    ConvertOperation.LORA_FORMAT: N_("Change the LoRA format"),
    ConvertOperation.PREFIX: N_("Change the key prefix"),
    ConvertOperation.REMAP: N_("Remap a LoRA to a larger generation"),
}


def operation_label(operation: ConvertOperation) -> str:
    """The words of the operation, as the page lists it."""
    return t(_LABELS[operation])


def _job_label(form: ConvertForm, name: str) -> str:
    if form.operation is ConvertOperation.PRECISION:
        return t("Convert {name} to {precision}", name=name, precision=form.precision)
    if form.operation is ConvertOperation.LORA_FORMAT:
        return t("Convert {name} to the {format} format", name=name, format=form.lora_format)
    if form.operation is ConvertOperation.PREFIX:
        return t("Change the key prefix of {name} to {prefix}", name=name, prefix=form.prefix)
    return t("Remap {name} to {blocks} blocks", name=name, blocks=form.target_blocks)


def convert_job(form: ConvertForm) -> JobSpec:
    """The job to queue: its label for the Queue page and the arguments of `convert_args`."""
    args = convert_args(form)
    return JobSpec(_job_label(form, Path(form.file.strip()).name), args)
