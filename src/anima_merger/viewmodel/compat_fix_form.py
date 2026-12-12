"""The Fix conflict form as plain values, and the command it stands for (no Qt).

`CompatFixForm` holds what the page shows, as text where the user types (a number is read when
the command is made, so a half-typed value is never lost). `compat_fix_args` turns the form into
the arguments of `anima-merger compat-fix` (`--check` for a check) with `jobs.spec.job_args`:
paths made absolute, `--option=value`. The rules are those of the command:

- the reference (`--keep`) is kept as it is; the LoRA to fix (`--fix`) is written again as the
  output, without the part it has in common with the reference;
- the amount is a number from 0 to 1, the directions `all` (an empty field) or a whole number
  from 1 to `MAX_FIX_RANK`, the blocks a list such as `0-13,20` (an empty field: every block);
- `--json` is sent only with a start (decision of the user, 2026-11-20): the command would write
  it with `--check` too, but a check of the page writes nothing, as on every other page, so it can
  be repeated without meeting a JSON name that is already taken.

The numbers are read with the same rules as the parser of the command (`cli_compat_fix_parser`),
with the messages in the language of the window. The page checks the form first with
`compat_fix_validation.validate_form`; `compat_fix_args` still refuses what it cannot write.
"""

import argparse
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.cli_compat_fix_parser import (
    FIX_METADATA_MODES,
    SIDES,
    amount_value,
    directions_value,
    parse_block_list,
)
from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS
from anima_merger.cli_parsers import KEEP_PRECISION
from anima_merger.core.arch import GENERATIONS
from anima_merger.core.compat_fix_request import ALL_DIRECTIONS, Directions
from anima_merger.core.compat_fix_thresholds import MAX_FIX_RANK, PAPER_SOFT_AMOUNT
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobOption, JobSpec, job_args
from anima_merger.viewmodel.bake_form import MAX_NUMBER_DIGITS
from anima_merger.viewmodel.listing import or_list

AUTOMATIC: Final = ""  # the generation the command works out itself
DEFAULT_AMOUNT: Final = "1"
DEFAULT_SIDE: Final = SIDES[0]
METADATA_MODES: Final = FIX_METADATA_MODES
DEFAULT_METADATA: Final = METADATA_MODES[0]
PRECISIONS: Final = LORA_PRECISIONS
MAX_TEXT_CHARS: Final = 200  # a longer amount, directions or blocks text is never a valid one

__all__ = [
    "ALL_DIRECTIONS",
    "AUTOMATIC",
    "DEFAULT_AMOUNT",
    "DEFAULT_METADATA",
    "DEFAULT_SIDE",
    "KEEP_PRECISION",
    "METADATA_MODES",
    "PRECISIONS",
    "SIDES",
    "CompatFixForm",
    "InvalidCompatFixForm",
    "check_choices",
    "compat_fix_args",
    "compat_fix_job",
    "compat_fix_json",
    "compat_fix_target",
    "parse_amount",
    "parse_blocks",
    "parse_directions",
    "parse_made_for",
]

_CHOICE_TEXTS: Final = {
    "side": N_("{value} is not a side. Choose one from the list: {choices}"),
    "metadata": N_("{value} is not a metadata mode. Choose one from the list: {choices}"),
    "precision": N_("{value} is not a precision. Choose one from the list: {choices}"),
}
_REFERENCE_MADE_FOR: Final = N_(
    "The generation the reference was made for (field Reference made for, in Advanced "
    "mode) must be {sizes} blocks, or Automatic, and {value} is not. Choose one from the list"
)
_FIX_MADE_FOR: Final = N_(
    "The generation the LoRA to fix was made for (field LoRA to fix made for, in Advanced "
    "mode) must be {sizes} blocks, or Automatic, and {value} is not. Choose one from the list"
)


class InvalidCompatFixForm(AnimaMergerError):
    """A value of the form that cannot be written as an option; the message says what to do.
    `field` names the field of the page it is about."""

    def __init__(self, message: str, field: str = "form") -> None:
        super().__init__(message)
        self.field = field


@dataclass(frozen=True)
class CompatFixForm:
    reference: str = ""
    fix: str = ""
    out: str = ""
    amount: str = DEFAULT_AMOUNT
    side: str = DEFAULT_SIDE
    directions: str = ""  # "" is all of them
    blocks: str = ""  # "" is every block
    precision: str = KEEP_PRECISION
    metadata: str = DEFAULT_METADATA
    no_hash: bool = False
    reference_blocks: str = AUTOMATIC
    fix_blocks: str = AUTOMATIC
    json: str = ""


def _absolute(text: str) -> Path | None:
    stripped = text.strip()
    return Path(os.path.abspath(stripped)) if stripped else None


def compat_fix_target(form: CompatFixForm) -> Path | None:
    """The output file as the command gets it: absolute, taken now, or None when none is given."""
    return _absolute(form.out)


def compat_fix_json(form: CompatFixForm) -> Path | None:
    """The JSON file as the command gets it with a start, or None when none is asked for."""
    return _absolute(form.json)


def _parsed[T](text: str, read: Callable[[str], T]) -> T | None:
    """`read(text)` with the parser's rule, or None when it refuses the text (or it is long)."""
    if len(text) > MAX_TEXT_CHARS:
        return None
    try:
        return read(text)
    except argparse.ArgumentTypeError:
        return None


def parse_amount(text: str) -> float:
    """The amount typed: a number from 0 to 1."""
    value = _parsed(text.strip(), amount_value)
    if value is None:
        raise InvalidCompatFixForm(
            t(
                "The amount must be a number from 0 to 1, and {value} is not. Type 1 to remove "
                "all the part the two LoRAs have in common, a smaller number such as {soft} (the "
                "soft projection of the paper) to remove only a share of it, or 0 to change "
                "nothing",
                value=short_text(text.strip()),
                soft=f"{PAPER_SOFT_AMOUNT:.2f}",
            ),
            "amount",
        )
    return value


def parse_directions(text: str) -> Directions:
    """The directions typed: all (an empty field, or the word all) or a whole number."""
    stripped = text.strip()
    if not stripped or stripped.lower() == ALL_DIRECTIONS:
        return ALL_DIRECTIONS
    value = _parsed(stripped, directions_value)
    if not isinstance(value, int):
        raise InvalidCompatFixForm(
            t(
                "The directions (in Advanced mode) must be empty, for all of them, or a whole "
                "number from 1 to {maximum}, and {value} is not. Type a number such as 4 to "
                "remove only the 4 strongest directions of the reference in each module",
                maximum=MAX_FIX_RANK,
                value=short_text(stripped),
            ),
            "directions",
        )
    return value


def parse_blocks(text: str) -> frozenset[int] | None:
    """The blocks typed, or None (an empty field) for every block."""
    stripped = text.strip()
    if not stripped:
        return None
    value = _parsed(stripped, parse_block_list)
    if value is None:
        raise InvalidCompatFixForm(
            t(
                "The blocks to correct (in Advanced mode) must be block numbers and ranges "
                "separated by commas, for example 0-13,20 (blocks 0 to 13 and block 20), with "
                "numbers from 0 to {last}, and {value} is not. Leave the field empty to correct "
                "every block",
                last=max(GENERATIONS) - 1,
                value=short_text(stripped),
            ),
            "blocks",
        )
    return value


def parse_made_for(text: str, field: str) -> int | None:
    """The generation typed for `field` (`reference-blocks` or `fix-blocks`), or None for
    Automatic."""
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
    words = {"sizes": or_list(list(GENERATIONS)), "value": short_text(stripped)}
    text = (
        t(_REFERENCE_MADE_FOR, **words)
        if field == "reference-blocks"
        else t(_FIX_MADE_FOR, **words)
    )
    raise InvalidCompatFixForm(text, field)


def check_choice(value: str, choices: tuple[str, ...], field: str) -> None:
    """Refuse a `value` of `field` (side, metadata or precision) that is not in `choices`."""
    if value not in choices:
        raise InvalidCompatFixForm(
            t(_CHOICE_TEXTS[field], value=short_text(value), choices=or_list(choices)), field
        )


def check_choices(form: CompatFixForm) -> None:
    """Refuse a side, metadata mode or precision that is not one of the command's."""
    check_choice(form.side, SIDES, "side")
    check_choice(form.metadata, METADATA_MODES, "metadata")
    check_choice(form.precision, (KEEP_PRECISION, *PRECISIONS), "precision")


def _file_options(form: CompatFixForm) -> list[JobOption]:
    reference, fix, target = _absolute(form.reference), _absolute(form.fix), compat_fix_target(form)
    if reference is None:
        raise InvalidCompatFixForm(
            t("There is no reference LoRA. Choose the LoRA that is kept as it is"), "reference"
        )
    if fix is None:
        raise InvalidCompatFixForm(
            t("There is no LoRA to fix. Choose the LoRA that is written again"), "fix"
        )
    if target is None:
        raise InvalidCompatFixForm(
            t("There is no output file. Choose where to save the fixed LoRA"), "out"
        )
    return [("--keep", str(reference)), ("--fix", str(fix)), ("--out", str(target))]


def _fix_options(form: CompatFixForm) -> list[JobOption]:
    options: list[JobOption] = [("--amount", repr(parse_amount(form.amount)))]
    if form.side != DEFAULT_SIDE:
        options.append(("--side", form.side))
    directions = parse_directions(form.directions)
    if directions != ALL_DIRECTIONS:
        options.append(("--directions", str(directions)))
    blocks = parse_blocks(form.blocks)
    if blocks is not None:
        options.append(("--blocks", ",".join(str(block) for block in sorted(blocks))))
    return options


def _output_options(form: CompatFixForm) -> list[JobOption]:
    options: list[JobOption] = []
    if form.precision != KEEP_PRECISION:
        options.append(("--precision", form.precision))
    if form.metadata != DEFAULT_METADATA:
        options.append(("--metadata", form.metadata))
    if form.no_hash:
        options.append("--no-hash")
    for option, text, field in (
        ("--keep-source-blocks", form.reference_blocks, "reference-blocks"),
        ("--fix-source-blocks", form.fix_blocks, "fix-blocks"),
    ):
        blocks = parse_made_for(text, field)
        if blocks is not None:
            options.append((option, str(blocks)))
    return options


def compat_fix_args(form: CompatFixForm, *, check: bool = False) -> tuple[str, ...]:
    """The arguments of the `compat-fix` job for `form` (`--check`: read the factors, report,
    and write nothing: the JSON is left out)."""
    options = _file_options(form)
    check_choices(form)
    options.extend(_fix_options(form))
    options.extend(_output_options(form))
    json_dest = compat_fix_json(form)
    if json_dest is not None and not check:
        options.append(("--json", str(json_dest)))
    if check:
        options.append("--check")
    return job_args("compat-fix", options=options)


def compat_fix_job(form: CompatFixForm, *, check: bool = False) -> JobSpec:
    """The job to queue: its label for the Queue page and the arguments of `compat_fix_args`."""
    args = compat_fix_args(form, check=check)
    name = Path(form.out.strip()).name
    label = (
        t("Check the conflict fix into {name}", name=name)
        if check
        else t("Fix the conflict into {name}", name=name)
    )
    return JobSpec(label, args)
