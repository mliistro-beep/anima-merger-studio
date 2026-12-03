"""The form of the Preview page, Image mode, and the `generate` command it stands for (no Qt).

`PreviewForm` holds what the page shows, as text where the user types; an empty number is the
default of `generate` and is not passed (the seed too: the command then uses its own). The size is
one of the ready-made formats (`preview_formats`) or, in Advanced mode, a custom width and height.
The prompt and the negative are composed with their templates and the trigger words of the LoRAs
(`preview_prompt`). `generate_args` turns the form into the arguments with `jobs.spec.job_args`:
paths made absolute and `--option=value`, so a prompt that starts with a dash stays one value.
The page checks the form first (`preview_validation`); `generate_args` still refuses what it
cannot write, with the field the problem is about.
"""

import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.jobs.spec import JobOption, JobSpec, PathList, job_args
from anima_merger.preview.output_name import IMAGE_SUFFIX
from anima_merger.preview.request import (
    MAX_CFG,
    MAX_FLOW_SHIFT,
    MAX_PROMPT_CHARS,
    MAX_SEED,
    MAX_SIDE,
    MAX_STEPS,
    MIN_SIDE,
    SAMPLERS,
    GenerationRequest,
)
from anima_merger.preview.vram_profile import SIDE_STEP
from anima_merger.viewmodel.bake_form import (
    MAX_NUMBER_DIGITS,
    BakeLoraRow,
    InvalidBakeForm,
    group_options,
)
from anima_merger.viewmodel.preview_formats import DEFAULT_FORMAT, size_of
from anima_merger.viewmodel.preview_merge import TemporaryMerge, merge_parts, merge_stem
from anima_merger.viewmodel.preview_prompt import compose_negative, compose_prompt

MAX_PAGE_LORAS: Final = 8  # the page's own limit (decision of the user); `generate` takes 16
_DECIMAL: Final = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", re.ASCII)


@dataclass(frozen=True)
class Defaults:
    width: int
    height: int
    steps: int
    cfg: float
    seed: int
    sampler: str
    flow_shift: float


def _defaults() -> Defaults:
    fields = GenerationRequest.model_fields
    values = {name: fields[name].default for name in Defaults.__dataclass_fields__}
    return Defaults(**values)


DEFAULTS: Final = _defaults()


class InvalidPreviewForm(AnimaMergerError):
    """A value of the form that cannot be written as an option; the message says what to do.
    `field` names the field of the page it is about."""

    def __init__(self, message: str, field: str) -> None:
        super().__init__(message)
        self.field = field


@dataclass(frozen=True)
class PreviewForm:
    checkpoint: str = ""
    prompt: str = ""
    negative: str = ""
    prompt_template: str = ""
    negative_template: str = ""
    loras: tuple[BakeLoraRow, ...] = ()
    seed: str = ""
    size_format: str = DEFAULT_FORMAT
    width: str = ""  # only with the custom format
    height: str = ""
    steps: str = ""
    cfg: str = ""
    sampler: str = ""  # "" is the default of the command
    flow_shift: str = ""
    out: str = ""
    no_hash: bool = False
    merge: TemporaryMerge | None = None  # from the Merge page, in the place of the checkpoint


# -- numbers -------------------------------------------------------------------------------------


def _whole(text: str, low: int, high: int, refuse: Callable[[], InvalidPreviewForm]) -> int | None:
    stripped = text.strip()
    if not stripped:
        return None
    # the length is bounded first: int() refuses a text of thousands of digits
    if stripped.isascii() and stripped.isdigit() and len(stripped) <= MAX_NUMBER_DIGITS:
        value = int(stripped)
        if low <= value <= high:
            return value
    raise refuse()


def _decimal(
    text: str, ok: Callable[[float], bool], refuse: Callable[[], InvalidPreviewForm]
) -> float | None:
    stripped = text.strip()
    if not stripped:
        return None
    value = float(stripped) if _DECIMAL.fullmatch(stripped) else math.nan
    if math.isfinite(value) and ok(value):
        return value
    raise refuse()


def parse_seed(text: str, field: str) -> int | None:
    return _whole(
        text,
        0,
        MAX_SEED,
        lambda: InvalidPreviewForm(
            t(
                "The seed must be a whole number from 0 to {maximum}. Type one, press Random "
                "seed, or clear the field to use {default}",
                maximum=MAX_SEED,
                default=DEFAULTS.seed,
            ),
            field,
        ),
    )


def parse_steps(text: str, field: str) -> int | None:
    return _whole(
        text,
        1,
        MAX_STEPS,
        lambda: InvalidPreviewForm(
            t(
                "The steps must be a whole number from 1 to {maximum}. Type one, or clear the "
                "field to use {default}",
                maximum=MAX_STEPS,
                default=DEFAULTS.steps,
            ),
            field,
        ),
    )


def parse_side(text: str, field: str) -> int | None:
    value = _whole(text, MIN_SIDE, MAX_SIDE, lambda: _side_problem(field))
    if value is not None and value % SIDE_STEP:
        raise _side_problem(field)
    return value


def _side_problem(field: str) -> InvalidPreviewForm:
    return InvalidPreviewForm(
        t(
            "The width and the height must be multiples of {step} from {low} to {high} pixels, "
            "such as 832, 1024 or 1216. Type one, or choose a ready-made format",
            step=SIDE_STEP,
            low=MIN_SIDE,
            high=MAX_SIDE,
        ),
        field,
    )


def parse_cfg(text: str, field: str) -> float | None:
    return _decimal(
        text,
        lambda value: 0 <= value <= MAX_CFG,
        lambda: InvalidPreviewForm(
            t(
                "The CFG must be a number from 0 to {maximum}, written with a point (such as "
                "6.5). Type one, or clear the field to use {default}",
                maximum=f"{MAX_CFG:g}",
                default=f"{DEFAULTS.cfg:g}",
            ),
            field,
        ),
    )


def parse_flow_shift(text: str, field: str) -> float | None:
    return _decimal(
        text,
        lambda value: 0 < value <= MAX_FLOW_SHIFT,
        lambda: InvalidPreviewForm(
            t(
                "The flow shift must be a number above 0 and up to {maximum}, written with a "
                "point. Type one, or clear the field to use {default}",
                maximum=f"{MAX_FLOW_SHIFT:g}",
                default=f"{DEFAULTS.flow_shift:g}",
            ),
            field,
        ),
    )


# -- the parts of the command --------------------------------------------------------------------


def final_prompt(form: PreviewForm) -> str:
    """The prompt `generate` gets: the template, the trigger words, the text typed."""
    return compose_prompt(form.prompt_template, form.prompt, [r.triggers for r in form.loras])


def final_negative(form: PreviewForm) -> str:
    return compose_negative(form.negative_template, form.negative)


def image_size(form: PreviewForm) -> tuple[int, int]:
    """The width and height of the image: the format's, or the custom ones (empty: default)."""
    ready = size_of(form.size_format)
    if ready is not None:
        return ready
    width = parse_side(form.width, "width")
    height = parse_side(form.height, "height")
    return (
        DEFAULTS.width if width is None else width,
        DEFAULTS.height if height is None else height,
    )


def preview_target(form: PreviewForm) -> Path | None:
    """The image file as the command gets it: absolute, or None (the command names it)."""
    out = form.out.strip()
    return Path(os.path.abspath(out)) if out else None


def text_options(form: PreviewForm) -> list[JobOption]:
    """`--prompt` and `--negative` as composed; InvalidPreviewForm when empty or too long."""
    prompt, negative = final_prompt(form), final_negative(form)
    if not prompt:
        raise InvalidPreviewForm(t("There is no prompt. Write what to draw"), "prompt")
    for text, field in ((prompt, "prompt"), (negative, "negative")):
        if len(text) > MAX_PROMPT_CHARS:
            raise InvalidPreviewForm(_too_long_text(len(text)), field)
    return [("--prompt", prompt), *([("--negative", negative)] if negative else [])]


def _too_long_text(length: int) -> str:
    return t(
        "The text sent is {length} characters long, with its template and trigger words, but "
        "at most {maximum} can be passed. Shorten the text or its template",
        length=length,
        maximum=MAX_PROMPT_CHARS,
    )


def _loras(form: PreviewForm) -> list[JobOption]:
    if len(form.loras) > MAX_PAGE_LORAS:
        raise InvalidPreviewForm(
            t(
                "{count} LoRAs are in the list, but this page takes at most {maximum}. Remove some",
                count=len(form.loras),
                maximum=MAX_PAGE_LORAS,
            ),
            "loras",
        )
    options: list[JobOption] = []
    for index, row in enumerate(form.loras):
        try:
            options.extend(group_options(row, index))
        except InvalidBakeForm as problem:
            raise InvalidPreviewForm(str(problem), problem.field) from problem
    return options


def sampler_options(form: PreviewForm) -> list[JobOption]:
    """`--sampler` when one is chosen; InvalidPreviewForm when it is not a sampler."""
    if not form.sampler:
        return []
    if form.sampler not in SAMPLERS:
        raise InvalidPreviewForm(
            t("The sampler must be one of the list. Choose one from the list"), "sampler"
        )
    return [("--sampler", form.sampler)]


def _values(form: PreviewForm) -> list[JobOption]:
    width, height = image_size(form)
    options: list[JobOption] = [("--width", str(width)), ("--height", str(height))]
    numbers = (
        ("--steps", parse_steps(form.steps, "steps")),
        ("--cfg", parse_cfg(form.cfg, "cfg")),
        ("--seed", parse_seed(form.seed, "seed")),
    )
    options += [(name, repr(value)) for name, value in numbers if value is not None]
    options += sampler_options(form)
    shift = parse_flow_shift(form.flow_shift, "flow-shift")
    if shift is not None:
        options.append(("--flow-shift", repr(shift)))
    return options


def output_options(form: PreviewForm) -> list[JobOption]:
    """`--out` when a file is given; InvalidPreviewForm when it is not a .png name."""
    target = preview_target(form)
    if target is None:
        return []
    if target.suffix.lower() != IMAGE_SUFFIX:
        raise InvalidPreviewForm(
            t(
                "The image file must end in {suffix}, such as image.png. Change the name, or "
                "clear the field to let the app name it",
                suffix=IMAGE_SUFFIX,
            ),
            "out",
        )
    return [("--out", str(target))]


def common_options(form: PreviewForm) -> list[JobOption]:
    """The options every preview command shares: the texts, the LoRAs, the values and
    `--no-hash` (not the model, which `explore` gives as a merge, nor `--out`)."""
    options: list[JobOption] = [*text_options(form), *_loras(form), *_values(form)]
    if form.no_hash:
        options.append("--no-hash")
    return options


def refuse_merge(form: PreviewForm) -> None:
    """InvalidPreviewForm, on the checkpoint field, when the form holds a temporary merge: the
    Blocks mode analyses one checkpoint."""
    if form.merge is not None:
        raise InvalidPreviewForm(
            t(
                "The Blocks mode works on one checkpoint, not on a temporary merge. Press Use a "
                "checkpoint, or save the merge on the Merge page and choose its file."
            ),
            "checkpoint",
        )


def base_options(form: PreviewForm) -> list[JobOption]:
    """The options `blocks` takes: the checkpoint, then `common_options` (no temporary merge:
    an analysis works on one checkpoint)."""
    refuse_merge(form)
    checkpoint = form.checkpoint.strip()
    if not checkpoint:
        raise InvalidPreviewForm(t("There is no checkpoint. Choose the checkpoint"), "checkpoint")
    return [("--model", os.path.abspath(checkpoint)), *common_options(form)]


def source_parts(form: PreviewForm) -> tuple[list[JobOption], tuple[PathList, ...]]:
    """What `generate` and `grid` make the image from, then `common_options`: the temporary
    merge (`--merge A B` and its options) when there is one, else the checkpoint."""
    if form.merge is None:
        return base_options(form), ()
    options, path_lists = merge_parts(form.merge)
    return [*options, *common_options(form)], path_lists


def model_stem(form: PreviewForm) -> str:
    """The model part of the names of the files, as the commands name them."""
    if form.merge is not None:
        return merge_stem(form.merge)
    return Path(form.checkpoint.strip()).stem


def source_name(form: PreviewForm) -> str:
    """The model in the label of a job: the checkpoint's file, or the files of the merge."""
    if form.merge is not None:
        return " + ".join(Path(model).name for model in form.merge.models)
    return Path(form.checkpoint.strip()).name


def generate_args(form: PreviewForm, *, check: bool = False) -> tuple[str, ...]:
    """The arguments of the `generate` job for `form` (`--check`: only what would be used)."""
    options, path_lists = source_parts(form)
    options += output_options(form)
    if check:
        options.append("--check")
    return job_args("generate", options=options, path_lists=path_lists)


def generate_job(form: PreviewForm, *, check: bool = False) -> JobSpec:
    """The job to queue: its label for the Queue page and the arguments of `generate_args`."""
    args = generate_args(form, check=check)
    name = source_name(form)
    label = (
        t("Check an image with {name}", name=name) if check else t("Image with {name}", name=name)
    )
    return JobSpec(label, args)
