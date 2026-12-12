"""The Bake form as plain values, and the command it stands for (no Qt).

`BakeForm` holds what the page shows, as text where the user types (a strength is read when the
command is made, so a half-typed number is never lost). Each LoRA is a `BakeLoraRow`; the order of
the rows is the order the LoRAs are applied in. `bake_args` turns the form into the arguments of
`anima-merger bake` (`--check` for a check) with `jobs.spec.job_args`: paths made absolute,
`--option=value`, the checkpoint after `--`. Every LoRA opens a group: `--lora`, then only the
per-LoRA options that are not at their default. The page checks the form first with
`bake_validation.validate_form`; `bake_args` still refuses what it cannot write.
"""

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.cli_lora_entries import DEFAULT_STRENGTH as CLI_DEFAULT_STRENGTH
from anima_merger.core.arch import GENERATIONS
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.source_limits import MAX_BAKE_LORAS
from anima_merger.i18n import t
from anima_merger.jobs.spec import JobOption, JobSpec, job_args
from anima_merger.viewmodel.listing import or_list
from anima_merger.viewmodel.merge_form import KEEP_PRECISION, PRECISIONS
from anima_merger.viewmodel.weights_edit import NEUTRAL_TEXT

MAX_LORAS: Final = MAX_BAKE_LORAS
DEFAULT_STRENGTH: Final = CLI_DEFAULT_STRENGTH
MAX_NUMBER_DIGITS: Final = 12  # longer whole numbers are never a block count or a rank
_PLAIN_NUMBER: Final = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", re.ASCII)
_GLOBAL_ONLY: Final = re.compile(r"global\s*=\s*([^,\s]+)")

__all__ = [
    "KEEP_PRECISION",
    "MAX_LORAS",
    "MAX_NUMBER_DIGITS",
    "PRECISIONS",
    "BakeForm",
    "BakeLoraRow",
    "InvalidBakeForm",
    "bake_args",
    "bake_job",
    "bake_target",
    "group_options",
    "parse_source_blocks",
    "parse_strength",
    "strength_is_default",
    "weights_is_default",
]


class InvalidBakeForm(AnimaMergerError):
    """A value of the form that cannot be written as an option; the message says what to do.
    `field` names the field of the page it is about."""

    def __init__(self, message: str, field: str = "form") -> None:
        super().__init__(message)
        self.field = field


@dataclass(frozen=True)
class BakeLoraRow:
    """One LoRA: the file, and the options of its group as typed ("" is the default)."""

    path: str = ""
    strength: str = ""
    weights: str = ""
    source_blocks: str = ""
    triggers: str = ""  # Preview only: the trigger words put before the prompt


@dataclass(frozen=True)
class BakeForm:
    checkpoint: str = ""
    loras: tuple[BakeLoraRow, ...] = ()
    precision: str = KEEP_PRECISION
    keep_prefix: bool = False
    no_hash: bool = False
    te_dir: str = ""
    out: str = ""


def parse_strength(text: str, field: str, number: int) -> float | None:
    """The strength typed for LoRA `number` (1 is the first), or None when the field is empty."""
    stripped = text.strip()
    if not stripped:
        return None
    value = float(stripped) if _PLAIN_NUMBER.fullmatch(stripped) else math.nan
    if not math.isfinite(value):
        raise InvalidBakeForm(
            t(
                "The strength of LoRA {number} must be a number written with a point, such as "
                "0.8 (negative to subtract the LoRA). Type a number like that, or clear the "
                "field to use 1",
                number=number,
            ),
            field,
        )
    return value


def parse_source_blocks(text: str, field: str, number: int) -> int | None:
    """The generation typed for LoRA `number` (28, 40 or 52), or None for automatic."""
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
    raise InvalidBakeForm(
        t(
            "The generation of LoRA {number} must be {sizes} blocks, or Automatic. Choose one "
            "from the list",
            number=number,
            sizes=or_list(list(GENERATIONS)),
        ),
        field,
    )


def strength_is_default(text: str) -> bool:
    """Whether the strength typed is the default (empty, or a number equal to 1)."""
    try:
        value = parse_strength(text, "strength", 0)
    except InvalidBakeForm:
        return False
    return value is None or value == DEFAULT_STRENGTH


def weights_is_default(text: str) -> bool:
    """Whether the weights typed are the default (empty, or `global=1` in any spelling)."""
    stripped = text.strip()
    if stripped in ("", NEUTRAL_TEXT):
        return True
    match = _GLOBAL_ONLY.fullmatch(stripped)  # the text the core writes: global=1.0
    return match is not None and strength_is_default(match.group(1)) and bool(match.group(1))


def bake_target(form: BakeForm) -> Path | None:
    """The output file as the command gets it: absolute, taken now, or None when none is given."""
    out = form.out.strip()
    return Path(os.path.abspath(out)) if out else None


def group_options(row: BakeLoraRow, index: int) -> list[JobOption]:
    """The options of the group of the LoRA at `index` (0 is the first): `--lora`, then only the
    per-LoRA options that are not at their default. The same for `bake` and `lora-merge`."""
    number = index + 1
    path = row.path.strip()
    if not path:
        raise InvalidBakeForm(
            t("LoRA {number} has no file. Choose its file, or remove the row", number=number),
            f"lora-{index}",
        )
    options: list[JobOption] = [("--lora", os.path.abspath(path))]
    strength = parse_strength(row.strength, f"lora-{index}-strength", number)
    if strength is not None and strength != DEFAULT_STRENGTH:
        options.append(("--strength", repr(strength)))
    if not weights_is_default(row.weights):
        options.append(("--weights", row.weights.strip()))
    blocks = parse_source_blocks(row.source_blocks, f"lora-{index}-source-blocks", number)
    if blocks is not None:
        options.append(("--source-blocks", str(blocks)))
    return options


def _too_many_text(count: int) -> str:
    return t(
        "{count} LoRAs are in the list, but a bake takes at most {maximum}. Remove some, or "
        "bake them in two steps (the result of the first is the checkpoint of the second)",
        count=count,
        maximum=MAX_LORAS,
    )


def bake_args(form: BakeForm, *, check: bool = False) -> tuple[str, ...]:
    """The arguments of the `bake` job for `form` (`--check`: only the checks, nothing written)."""
    checkpoint = form.checkpoint.strip()
    if not checkpoint:
        raise InvalidBakeForm(
            t("There is no checkpoint. Choose the checkpoint to bake into"), "checkpoint"
        )
    if not form.loras:
        raise InvalidBakeForm(t("There is no LoRA to bake in. Add at least one LoRA"), "loras")
    if len(form.loras) > MAX_LORAS:
        raise InvalidBakeForm(_too_many_text(len(form.loras)), "loras")
    target = bake_target(form)
    if target is None:
        raise InvalidBakeForm(
            t("There is no output file. Choose where to save the new checkpoint"), "out"
        )
    options: list[JobOption] = [("--out", str(target))]
    for index, row in enumerate(form.loras):
        options.extend(group_options(row, index))
    if form.precision != KEEP_PRECISION:
        options.append(("--precision", form.precision))
    if form.keep_prefix:
        options.append("--keep-prefix")
    if form.no_hash:
        options.append("--no-hash")
    if form.te_dir.strip():
        options.append(("--te-dir", os.path.abspath(form.te_dir.strip())))
    if check:
        options.append("--check")
    return job_args("bake", options=options, positionals=[Path(checkpoint)])


def bake_job(form: BakeForm, *, check: bool = False) -> JobSpec:
    """The job to queue: its label for the Queue page and the arguments of `bake_args`."""
    args = bake_args(form, check=check)
    name = Path(form.out.strip()).name
    label = (
        t("Check the bake into {name}", name=name) if check else t("Bake into {name}", name=name)
    )
    return JobSpec(label, args)
