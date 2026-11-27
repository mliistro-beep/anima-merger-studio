"""The Explore mode of the Preview page: the merge it tries and the `explore` job (no Qt).

`explore` makes several temporary merges of the same checkpoints, each with its own random
weight for every block, and one image from each. The page takes the checkpoints in a list of its
own (the Checkpoint field is not used), at most 3, as many as the Merge page holds, so that a
merge it likes can be saved there. The weight seed of each image comes from the explore seed
(`preview.explore_seeds.weight_seeds`); the page always gives one at Start (a new one when the
field is empty), so it knows the seed of every image and can fill the Merge page with it.
"""

import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from anima_merger.cli_merge_options import DEFAULT_METHOD, DEFAULT_NEW_BLOCKS, NEW_BLOCKS_MODES
from anima_merger.core.methods_registry import METHODS
from anima_merger.core.source_limits import MAX_RANDOM_SEED
from anima_merger.core.weights_names import MAX_WEIGHT
from anima_merger.i18n import t
from anima_merger.jobs.spec import JobOption, JobSpec, job_args
from anima_merger.preview.explore_seeds import (
    DEFAULT_COUNT,
    DEFAULT_HIGH,
    DEFAULT_LOW,
    fresh_explore_seed,
    weight_seeds,
)
from anima_merger.preview.grid_axes import MAX_CELLS, MODEL_SUFFIX
from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource
from anima_merger.viewmodel.preview_form import InvalidPreviewForm, PreviewForm, common_options

MAX_EXPLORE_MODELS: Final = 3  # the models the Merge page holds (A, B, C)
MIN_EXPLORE_MODELS: Final = 2
_WHOLE = re.compile(r"[0-9]{1,10}")
_PLAIN_NUMBER = re.compile(r"-?[0-9]+(\.[0-9]+)?")


@dataclass(frozen=True)
class ExploreForm:
    models: tuple[str, ...] = ()  # the checkpoints merged, in the order of their roles
    method: str = DEFAULT_METHOD
    low: str = ""  # empty: DEFAULT_LOW
    high: str = ""  # empty: DEFAULT_HIGH
    count: str = ""  # empty: DEFAULT_COUNT
    explore_seed: str = ""  # empty: a new one at Start
    new_blocks: str = DEFAULT_NEW_BLOCKS


def _models(form: ExploreForm) -> tuple[Path, ...]:
    paths = tuple(Path(text.strip()) for text in form.models if text.strip())
    if not MIN_EXPLORE_MODELS <= len(paths) <= MAX_EXPLORE_MODELS:
        raise InvalidPreviewForm(
            t(
                "Choose {low} or {high} checkpoints to merge (the Merge page, where a merge you "
                "like is saved, holds at most {high}).",
                low=MIN_EXPLORE_MODELS,
                high=MAX_EXPLORE_MODELS,
            ),
            "explore-models",
        )
    seen: set[str] = set()
    for path in paths:
        same = os.path.normpath(os.path.abspath(path))
        if same in seen:
            raise InvalidPreviewForm(
                t(
                    "{name} is in the list twice. Remove one: a merge needs different checkpoints.",
                    name=path.name,
                ),
                "explore-models",
            )
        seen.add(same)
        if not path.name.endswith(MODEL_SUFFIX):
            raise InvalidPreviewForm(
                t(
                    "{name} is not a checkpoint: choose files that end in {suffix}.",
                    name=path.name,
                    suffix=MODEL_SUFFIX,
                ),
                "explore-models",
            )
    return paths


def _method(form: ExploreForm, count: int) -> str:
    info = METHODS.get(form.method)
    if info is None:
        raise InvalidPreviewForm(
            t(
                "{method} is not a method of the merge. Choose one in the list.",
                method=form.method,
            ),
            "explore-method",
        )
    most = MAX_EXPLORE_MODELS if info.variable_count else len(info.roles)
    if not info.min_inputs <= count <= most:
        raise InvalidPreviewForm(
            t(
                "The method {method} merges from {low} to {high} checkpoints, and the list has "
                "{count}. Add or remove checkpoints, or choose another method.",
                method=form.method,
                low=info.min_inputs,
                high=most,
                count=count,
            ),
            "explore-models",
        )
    return form.method


def _bound(text: str, default: float, field: str) -> float:
    stripped = text.strip()
    if not stripped:
        return default
    value = float(stripped) if _PLAIN_NUMBER.fullmatch(stripped) else math.nan
    if not abs(value) <= MAX_WEIGHT:  # NaN fails too
        raise InvalidPreviewForm(
            t(
                "A weight must be a number from -{limit} to {limit}, written with a point, such "
                "as 0.3. Type one, or clear the field to use the default.",
                limit=f"{MAX_WEIGHT:g}",
            ),
            field,
        )
    return value


def _bound_texts(form: ExploreForm) -> tuple[str, str]:
    """The bounds as the command and the Merge page get them: as typed (checked), or the
    defaults; never rewritten, so that 0.00001 stays 0.00001."""
    _bounds(form)
    return (
        form.low.strip() or f"{DEFAULT_LOW:g}",
        form.high.strip() or f"{DEFAULT_HIGH:g}",
    )


def _bounds(form: ExploreForm) -> tuple[float, float]:
    low = _bound(form.low, DEFAULT_LOW, "explore-low")
    high = _bound(form.high, DEFAULT_HIGH, "explore-high")
    if low > high:
        raise InvalidPreviewForm(
            t(
                "The lowest weight {low} is above the highest {high}. Give a lowest weight that "
                "is not above the highest.",
                low=f"{low:g}",
                high=f"{high:g}",
            ),
            "explore-low",
        )
    return low, high


def _count(form: ExploreForm) -> int:
    text = form.count.strip()
    if not text:
        return DEFAULT_COUNT
    if not (_WHOLE.fullmatch(text) and 1 <= int(text) <= MAX_CELLS):
        raise InvalidPreviewForm(
            t(
                "The tries must be a whole number from 1 to {maximum}. Type one, or clear the "
                "field to use {default}.",
                maximum=MAX_CELLS,
                default=DEFAULT_COUNT,
            ),
            "explore-count",
        )
    return int(text)


def _explore_seed(form: ExploreForm) -> int | None:
    text = form.explore_seed.strip()
    if not text:
        return None
    if not (_WHOLE.fullmatch(text) and int(text) <= MAX_RANDOM_SEED):
        raise InvalidPreviewForm(
            t(
                "The explore seed must be a whole number from 0 to {maximum}. Type one, press "
                "New seed, or clear the field to get a new one at Start.",
                maximum=MAX_RANDOM_SEED,
            ),
            "explore-seed",
        )
    return int(text)


def explore_options(form: ExploreForm) -> list[JobOption]:
    """The options of the merge and of the tries (not `--merge`, a list of files: see
    `explore_args`); InvalidPreviewForm with the field of the first problem."""
    method = _method(form, len(_models(form)))
    low, high = _bound_texts(form)
    options: list[JobOption] = [
        ("--method", method),
        ("--low", low),
        ("--high", high),
        ("--count", str(_count(form))),
    ]
    seed = _explore_seed(form)
    if seed is not None:
        options.append(("--explore-seed", str(seed)))
    if form.new_blocks not in NEW_BLOCKS_MODES:
        raise InvalidPreviewForm(
            t(
                "The blocks only the larger model has must be {names}. Choose one in the list.",
                names=" or ".join(NEW_BLOCKS_MODES),
            ),
            "explore-new-blocks",
        )
    if form.new_blocks != DEFAULT_NEW_BLOCKS:
        options.append(("--new-blocks", form.new_blocks))
    return options


def explore_args(
    base: PreviewForm, form: ExploreForm, folder: Path | None, *, check: bool = False
) -> tuple[str, ...]:
    """The arguments of the `explore` job (no folder for a check)."""
    options = [*common_options(base), *explore_options(form)]
    if folder is not None:
        options.append(("--out", str(folder)))
    if check:
        options.append("--check")
    return job_args("explore", options=options, path_lists=(("--merge", _models(form)),))


def explore_job(
    base: PreviewForm, form: ExploreForm, folder: Path | None, *, check: bool = False
) -> JobSpec:
    args = explore_args(base, form, folder, check=check)
    name = " + ".join(path.name for path in _models(form))
    if check:
        return JobSpec(t("Check an exploration of {name}", name=name), args)
    return JobSpec(t("Exploration of {name}", name=name), args)


def explore_cell_count(form: ExploreForm) -> int | None:
    try:
        return _count(form)
    except InvalidPreviewForm:
        return None


def with_explore_seed(
    form: ExploreForm, *, choose: Callable[[], int] = fresh_explore_seed
) -> ExploreForm:
    """The form with an explore seed: the one given, or a new one."""
    if form.explore_seed.strip():
        return form
    return replace(form, explore_seed=str(choose()))


def cell_weight_seeds(form: ExploreForm) -> tuple[int, ...]:
    """The weight seed of each image, in their order; () without an explore seed."""
    seed = _explore_seed(form)
    return () if seed is None else weight_seeds(seed, _count(form))


def explore_stem(form: ExploreForm) -> str:
    """The model part of the name of the folder, as `explore` names it: merge_ and model A."""
    return f"merge_{_models(form)[0].stem}"


def merge_form_for(current: MergeForm, form: ExploreForm, weight_seed: int) -> MergeForm:
    """The form of the Merge page that saves the merge of the image of `weight_seed`: the
    models, the method, the random weights of that seed with the bounds, the new blocks. The
    other choices of that page (precision, file, ...) stay."""
    models = [str(path) for path in _models(form)] + ["", ""]
    low, high = _bound_texts(form)
    return replace(
        current,
        model_a=models[0],
        model_b=models[1],
        model_c=models[2],
        method=_method(form, len(_models(form))),
        source=WeightsSource.RANDOM,
        seed=str(weight_seed),
        low=low,
        high=high,
        new_blocks=form.new_blocks,
    )


def replaces_merge_choices(current: MergeForm, wanted: MergeForm) -> bool:
    """Whether filling the Merge page with `wanted` would replace models or weights the user had
    chosen there: other models, or the same in other roles (compared in order, with the paths
    normalised), or another method, source, seed, bounds or new blocks. An empty Merge page has
    nothing to replace."""
    if not current.models():
        return False

    def norm(form: MergeForm) -> tuple[str, ...]:
        return tuple(os.path.normpath(os.path.abspath(text)) for text in form.models())

    def weights(form: MergeForm) -> tuple[object, ...]:
        return (form.method, form.source, form.seed, form.low, form.high, form.new_blocks)

    return norm(current) != norm(wanted) or weights(current) != weights(wanted)
