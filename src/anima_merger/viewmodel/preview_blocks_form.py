"""The Blocks mode of the Preview page: its options and the arguments of the `blocks` job (no Qt).

`blocks` finds which blocks of a LoRA matter for an image: a reference image, one image for each
group of blocks scaled to a value (0 removes them), and one with the LoRA off. It analyses the
first `--lora`, so the page puts the LoRA chosen in "LoRA analysed" first and keeps the others
in their order (they stay in every image). The groups are a number (default 4); in Advanced mode
a list of blocks such as 0-10,18-27 can take their place. The base of the form is the one of the
Image mode (`preview_form.base_options`), always with a checkpoint: a temporary merge from the
Merge page is refused (`preview_form.refuse_merge`), since the analysis works on one file.
"""

import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from anima_merger.cli_blocks_parser import (
    DEFAULT_GROUPS,
    DEFAULT_VALUE,
    UNCHANGED_VALUE,
    VALUE_LIMIT,
)
from anima_merger.i18n import t
from anima_merger.jobs.spec import JobOption, JobSpec, job_args
from anima_merger.preview.block_ranges import (
    EXTRA_CELLS,
    LIST_EXAMPLE,
    BlockListError,
    parse_block_list,
)
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.viewmodel.bake_form import InvalidBakeForm, parse_strength
from anima_merger.viewmodel.preview_form import (
    InvalidPreviewForm,
    PreviewForm,
    base_options,
    refuse_merge,
)

MAX_GROUPS: Final = MAX_CELLS - EXTRA_CELLS
_WHOLE = re.compile(r"[0-9]{1,3}")
_PLAIN_NUMBER = re.compile(r"-?[0-9]+(\.[0-9]+)?")


@dataclass(frozen=True)
class BlocksForm:
    lora: str = "1"  # the LoRA analysed, from 1; "" when the one chosen left the list
    groups: str = ""  # empty: DEFAULT_GROUPS
    value: str = ""  # empty: DEFAULT_VALUE
    blocks: str = ""  # a list such as 0-10,18-27, instead of the groups (Advanced mode)
    lora_path: str = ""  # the file of the LoRA analysed, so that it is found again when the
    # list changes ("" until one is chosen: the first)


def _analysed(base: PreviewForm, form: BlocksForm) -> int:
    """The index (from 0) of the LoRA analysed; InvalidPreviewForm when there is none."""
    if not base.loras:
        raise InvalidPreviewForm(
            t("Add the LoRA to analyse: the Blocks mode needs at least one LoRA."), "blocks-lora"
        )
    text = form.lora.strip()
    if not text:
        raise InvalidPreviewForm(
            t("The LoRA chosen to analyse is no longer in the list. Choose one in LoRA analysed."),
            "blocks-lora",
        )
    if not (_WHOLE.fullmatch(text) and 1 <= int(text) <= len(base.loras)):
        raise InvalidPreviewForm(
            t(
                "LoRA {number} is not in the list. Choose the LoRA to analyse in the list.",
                number=text,
            ),
            "blocks-lora",
        )
    index = int(text) - 1
    try:
        strength = parse_strength(base.loras[index].strength, "blocks-lora", index + 1)
    except InvalidBakeForm as problem:
        raise InvalidPreviewForm(str(problem), "blocks-lora") from problem
    if strength == 0:
        raise InvalidPreviewForm(
            t(
                "The LoRA analysed has strength 0, so it is not applied and every image would be "
                "the same. Give it the strength you use it at, such as 1."
            ),
            "blocks-lora",
        )
    return index


def _value(form: BlocksForm) -> float:
    text = form.value.strip()
    if not text:
        return DEFAULT_VALUE
    number = float(text) if _PLAIN_NUMBER.fullmatch(text) else math.nan
    if not abs(number) <= VALUE_LIMIT:  # NaN fails too
        raise InvalidPreviewForm(
            t(
                "The value must be a number from -{limit} to {limit}, written with a point: 0 "
                "removes the blocks, 0.5 halves them. Type one, or clear the field to use 0.",
                limit=f"{VALUE_LIMIT:g}",
            ),
            "blocks-value",
        )
    if number == UNCHANGED_VALUE:
        raise InvalidPreviewForm(
            t(
                "The value 1 leaves the blocks as they are, so every image would be the same as "
                "the reference. Use another value, such as 0 (remove them) or 0.5 (halve them)."
            ),
            "blocks-value",
        )
    return number


def _groups(form: BlocksForm) -> int:
    text = form.groups.strip()
    if not text:
        return DEFAULT_GROUPS
    if not (_WHOLE.fullmatch(text) and 1 <= int(text) <= MAX_GROUPS):
        raise InvalidPreviewForm(
            t(
                "The groups must be a whole number from 1 to {maximum}. Type one, or clear the "
                "field to use {default}.",
                maximum=MAX_GROUPS,
                default=DEFAULT_GROUPS,
            ),
            "blocks-groups",
        )
    return int(text)


def _items(form: BlocksForm) -> int:
    """The number of items of the list of blocks."""
    try:
        return len(parse_block_list(form.blocks.strip()))
    except BlockListError:
        raise InvalidPreviewForm(
            t(
                "Write the blocks to try as blocks and ranges, such as {example}: each item makes "
                "one image, at most {maximum}.",
                example=LIST_EXAMPLE,
                maximum=MAX_GROUPS,
            ),
            "blocks-list",
        ) from None


def blocks_cell_count(form: BlocksForm) -> int | None:
    """The images of the analysis with the reference and the LoRA off, or None while the groups
    or the list cannot be read."""
    try:
        tried = _items(form) if form.blocks.strip() else _groups(form)
    except InvalidPreviewForm:
        return None
    return tried + EXTRA_CELLS


def blocks_options(base: PreviewForm, form: BlocksForm) -> list[JobOption]:
    """`--value` and `--groups` or `--blocks`; InvalidPreviewForm with the field of the problem
    (a temporary merge first: an analysis works on one checkpoint)."""
    refuse_merge(base)
    _analysed(base, form)
    options: list[JobOption] = [("--value", repr(_value(form)))]
    if form.blocks.strip():
        _items(form)
        options.append(("--blocks", form.blocks.strip()))
    else:
        options.append(("--groups", str(_groups(form))))
    return options


def _ordered(base: PreviewForm, form: BlocksForm) -> PreviewForm:
    """The base with the LoRA analysed first: `blocks` analyses the first one."""
    index = _analysed(base, form)
    others = tuple(row for number, row in enumerate(base.loras) if number != index)
    return replace(base, loras=(base.loras[index], *others))


def blocks_args(
    base: PreviewForm, form: BlocksForm, folder: Path | None, *, check: bool = False
) -> tuple[str, ...]:
    """The arguments of the `blocks` job (no folder for a check)."""
    options = [*base_options(_ordered(base, form)), *blocks_options(base, form)]
    if folder is not None:
        options.append(("--out", str(folder)))
    if check:
        options.append("--check")
    return job_args("blocks", options=options)


def blocks_job(
    base: PreviewForm, form: BlocksForm, folder: Path | None, *, check: bool = False
) -> JobSpec:
    args = blocks_args(base, form, folder, check=check)
    name = Path(base.checkpoint.strip()).name
    if check:
        return JobSpec(t("Check a block analysis with {name}", name=name), args)
    return JobSpec(t("Block analysis with {name}", name=name), args)
