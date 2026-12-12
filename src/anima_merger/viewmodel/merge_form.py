"""The Merge form as plain values, and the command it stands for (no Qt).

`MergeForm` holds what the page shows, as text where the user types (a seed or a bound is checked
when the command is made, so a half-typed number is never lost). `merge_args` turns it into the
arguments of `anima-merger merge` (`--check` for a check) with `jobs.spec.job_args`: paths made
absolute, `--option=value`, the models after `--`. The page checks the form first with
`merge_validation.validate_form`; `merge_args` still refuses what it cannot write.
"""

import math
import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

from anima_merger.cli_merge_options import DEFAULT_METHOD, DEFAULT_NEW_BLOCKS, NEW_BLOCKS_MODES
from anima_merger.cli_merge_usage import preset_ignores_low
from anima_merger.core.arch import ArchProfile
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.source_limits import MAX_RANDOM_SEED
from anima_merger.core.weights import BlockWeights
from anima_merger.core.weights_options import build_weights
from anima_merger.core.weights_presets import PRESETS
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobOption, JobSpec, job_args

# The values of `--precision` (a test keeps them equal to the ones of the command line).
KEEP_PRECISION: Final = "keep"
PRECISIONS: Final = ("fp32", "bf16", "fp16", "fp8")
MODEL_SLOTS: Final = 3  # the fields A, B and C of the page

__all__ = [
    "DEFAULT_METHOD",
    "DEFAULT_NEW_BLOCKS",
    "KEEP_PRECISION",
    "MODEL_SLOTS",
    "NEW_BLOCKS_MODES",
    "PRECISIONS",
    "InvalidMergeForm",
    "MergeForm",
    "WeightsChoice",
    "WeightsSource",
    "merge_args",
    "merge_job",
    "merge_target",
    "parse_bound",
    "parse_seed",
    "weights_choice",
]


class InvalidMergeForm(AnimaMergerError):
    """A value of the form that cannot be written as an option; the message says what to do.
    `field` names the field of the page it is about."""

    def __init__(self, message: str, field: str = "form") -> None:
        super().__init__(message)
        self.field = field


class WeightsSource(StrEnum):
    PRESET = "preset"  # a shape over the blocks, with its bounds
    MANUAL = "manual"  # the text of the block weights
    RANDOM = "random"  # repeatable random weights from a seed


@dataclass(frozen=True)
class MergeForm:
    model_a: str = ""
    model_b: str = ""
    model_c: str = ""
    method: str = DEFAULT_METHOD
    source: WeightsSource = WeightsSource.PRESET
    weights_text: str = ""
    preset: str = ""
    seed: str = ""
    low: str = ""
    high: str = ""
    precision: str = KEEP_PRECISION
    keep_prefix: bool = False
    new_blocks: str = DEFAULT_NEW_BLOCKS
    no_hash: bool = False
    out: str = ""

    def models(self) -> tuple[str, ...]:
        """The models that are filled in, trimmed, in the order of their roles."""
        texts = (self.model_a, self.model_b, self.model_c)
        return tuple(text.strip() for text in texts if text.strip())


def _seed_in_range(digits: str) -> bool:
    """The length first: Python refuses to turn thousands of digits into a number."""
    significant = digits.lstrip("0") or "0"
    return len(significant) <= len(str(MAX_RANDOM_SEED)) and int(significant) <= MAX_RANDOM_SEED


def parse_seed(text: str) -> int | None:
    """The seed typed, or None when the field is empty."""
    stripped = text.strip()
    if not stripped:
        return None
    if not (stripped.isascii() and stripped.isdigit()) or not _seed_in_range(stripped):
        raise InvalidMergeForm(
            t(
                "The seed must be a whole number from 0 to {maximum}, such as 42: no point, no "
                "letters, no minus sign. Type a number like that, or choose another way to give "
                "the weights",
                maximum=MAX_RANDOM_SEED,
            ),
            "seed",
        )
    return int(stripped.lstrip("0") or "0")


_BOUND_MESSAGES: Final = {
    "low": N_(
        "The lower value must be a number written with a point, such as 0.5. Type a number like "
        "that, or clear the field to use the default"
    ),
    "high": N_(
        "The upper value must be a number written with a point, such as 0.5. Type a number like "
        "that, or clear the field to use the default"
    ),
}


def parse_bound(text: str, field: str) -> float | None:
    """A lower or upper value typed (`field` is `low` or `high`), or None when the field is
    empty."""
    stripped = text.strip()
    if not stripped:
        return None
    try:
        value = float(stripped)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise InvalidMergeForm(t(_BOUND_MESSAGES[field]), field)
    return value


@dataclass(frozen=True)
class WeightsChoice:
    """The weights the form asks for, read and ready: exactly one of `weights`, `preset` and
    `random_seed` is set, and the bounds only with a preset or a seed."""

    weights: str | None = None
    preset: str | None = None
    random_seed: int | None = None
    low: float | None = None
    high: float | None = None

    def options(self) -> list[JobOption]:
        """The options that give these weights."""
        if self.weights is not None:
            return [("--weights", self.weights)]
        given: list[JobOption] = []
        if self.preset is not None:
            given.append(("--preset", self.preset))
        if self.random_seed is not None:
            given.append(("--random-seed", str(self.random_seed)))
        for flag, value in (("--low", self.low), ("--high", self.high)):
            if value is not None:
                given.append((flag, repr(value)))
        return given

    def build(self, profile: ArchProfile) -> BlockWeights:
        """The weights for a model layout; the errors of the weights code go on."""
        return build_weights(
            profile,
            weights=self.weights,
            preset=self.preset,
            random_seed=self.random_seed,
            low=self.low,
            high=self.high,
        )


def weights_choice(form: MergeForm) -> WeightsChoice | None:
    """What the form asks for, or None when it gives no weights (the automatic methods need
    none). A bound that a preset ignores (the lower value of a flat one) is left out."""
    if form.source is WeightsSource.MANUAL:
        text = form.weights_text.strip()
        return WeightsChoice(weights=text) if text else None
    if form.source is WeightsSource.PRESET:
        name = form.preset.strip()
        if not name:
            return None
        ignores_low = name in PRESETS and preset_ignores_low(PRESETS[name])
        low = None if ignores_low else parse_bound(form.low, "low")
        return WeightsChoice(preset=name, low=low, high=parse_bound(form.high, "high"))
    seed = parse_seed(form.seed)
    if seed is None:
        return None
    return WeightsChoice(
        random_seed=seed,
        low=parse_bound(form.low, "low"),
        high=parse_bound(form.high, "high"),
    )


def _other_options(form: MergeForm) -> list[JobOption]:
    options: list[JobOption] = []
    if form.precision != KEEP_PRECISION:
        options.append(("--precision", form.precision))
    if form.keep_prefix:
        options.append("--keep-prefix")
    if form.new_blocks != DEFAULT_NEW_BLOCKS:
        options.append(("--new-blocks", form.new_blocks))
    if form.no_hash:
        options.append("--no-hash")
    return options


def merge_target(form: MergeForm) -> Path | None:
    """The output file as the command gets it: absolute, taken now (a later change of the
    working folder or of the form does not move it), or None when no output is given."""
    out = form.out.strip()
    return Path(os.path.abspath(out)) if out else None


def merge_args(form: MergeForm, *, check: bool = False) -> tuple[str, ...]:
    """The arguments of the `merge` job for `form` (`--check`: only the checks, nothing written)."""
    models = form.models()
    if not models:
        raise InvalidMergeForm(t("There are no models to merge. Choose model A and model B first"))
    target = merge_target(form)
    if target is None:
        raise InvalidMergeForm(t("There is no output file. Choose where to save the merged model"))
    options: list[JobOption] = [
        ("--method", form.method),
        ("--out", str(target)),
        *(choice.options() if (choice := weights_choice(form)) else []),
        *_other_options(form),
    ]
    if check:
        options.append("--check")
    return job_args("merge", options=options, positionals=[Path(model) for model in models])


def merge_job(form: MergeForm, *, check: bool = False) -> JobSpec:
    """The job to queue: its label for the Queue page and the arguments of `merge_args`."""
    name = Path(form.out.strip()).name
    label = (
        t("Check the merge into {name}", name=name) if check else t("Merge into {name}", name=name)
    )
    return JobSpec(label, merge_args(form, check=check))
