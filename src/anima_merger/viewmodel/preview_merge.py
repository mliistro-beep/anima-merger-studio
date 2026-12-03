"""A temporary merge sent from the Merge page to the Preview page (no Qt).

The Merge page's "Try in the Preview" hands over what its form asks for: the models in the order
of their roles, the method, the weights (written by hand, a preset or random weights from a seed,
with their bounds) and the blocks only the larger model has. The precision and the output file
are not part of it: the preview merges in memory and saves nothing. `generate` and `grid` then
get `--merge A B` with those options instead of `--model`. The weights are read with the code of
the Merge page (`merge_form.weights_choice`), so the preview merges what that page would save.
"""

from dataclasses import dataclass
from pathlib import Path

from anima_merger.cli_merge_options import DEFAULT_NEW_BLOCKS
from anima_merger.core.methods_registry import METHODS
from anima_merger.i18n import t
from anima_merger.jobs.spec import JobOption, PathList
from anima_merger.viewmodel.merge_choices import method_label, models_range
from anima_merger.viewmodel.merge_form import (
    InvalidMergeForm,
    MergeForm,
    WeightsChoice,
    parse_bound,
    weights_choice,
)

_SHOWN_WEIGHTS = 80  # the characters of written weights the summary shows
_WEIGHT_FLAGS = ("--weights", "--preset", "--random-seed")


@dataclass(frozen=True)
class TemporaryMerge:
    models: tuple[str, ...]  # in the order of their roles, A first
    method: str
    weights: WeightsChoice | None  # None: an automatic method with its natural default
    new_blocks: str = DEFAULT_NEW_BLOCKS
    # the blocks of model A, which the merge has (A is the largest): None while not known
    block_count: int | None = None
    # the lower value of a preset that does not use it (`flat`), for the presets of a grid axis
    unused_low: float | None = None


def _unused_low(form: MergeForm, choice: WeightsChoice | None) -> float | None:
    """The lower value the form holds while its preset does not use it. The field is off then, so
    what cannot be read there is no problem of the merge: it is left out."""
    if choice is None or choice.preset is None or choice.low is not None:
        return None
    try:
        return parse_bound(form.low, "low")
    except InvalidMergeForm:
        return None


def temporary_merge(form: MergeForm, block_count: int | None = None) -> TemporaryMerge:
    """The merge the Merge page's form asks for, with the block count of its model A;
    InvalidMergeForm when it cannot be made (too few models, no weights for a method that needs
    them, a value that cannot be read)."""
    models = form.models()
    low, high = models_range(form.method)
    if not low <= len(models) <= high:
        raise InvalidMergeForm(
            t(
                "The method {method} merges from {low} to {high} models, and the Merge page has "
                "{count}. Choose the models there first.",
                method=method_label(form.method),
                low=low,
                high=high,
                count=len(models),
            )
        )
    choice = weights_choice(form)
    if choice is None and METHODS[form.method].needs_weights:
        raise InvalidMergeForm(
            t(
                "The method {method} needs weights, and the Merge page gives none. Choose a "
                "preset, write the weights or give a random seed there first.",
                method=method_label(form.method),
            )
        )
    low_value = _unused_low(form, choice)
    return TemporaryMerge(models, form.method, choice, form.new_blocks, block_count, low_value)


def merge_parts(merge: TemporaryMerge) -> tuple[list[JobOption], tuple[PathList, ...]]:
    """The options of the merge and the list of its models (`--merge A B`)."""
    options: list[JobOption] = [("--method", merge.method)]
    if merge.weights is not None:
        options += merge.weights.options()
    if merge.new_blocks != DEFAULT_NEW_BLOCKS:
        options.append(("--new-blocks", merge.new_blocks))
    return options, (("--merge", tuple(Path(model) for model in merge.models)),)


def weight_flags(merge: TemporaryMerge) -> tuple[str, ...]:
    """Which of --weights, --preset and --random-seed the merge gives (a grid axis of the
    weights may not be given with some of them)."""
    if merge.weights is None:
        return ()
    names = {
        option[0] if isinstance(option, tuple) else option for option in merge.weights.options()
    }
    return tuple(flag for flag in _WEIGHT_FLAGS if flag in names)


def _shortened(text: str) -> str:
    """On one line, cut at `_SHOWN_WEIGHTS` characters."""
    line = " ".join(text.split())
    return line if len(line) <= _SHOWN_WEIGHTS else f"{line[:_SHOWN_WEIGHTS]}..."


def _weights_text(merge: TemporaryMerge) -> str:
    choice = merge.weights
    if choice is None:
        return t("automatic weights")
    if choice.weights is not None:
        return t("weights {text}", text=_shortened(choice.weights))
    if choice.preset is not None:
        return t("preset {name}", name=choice.preset)
    return t("random weights, seed {seed}", seed=choice.random_seed)


def merge_summary(merge: TemporaryMerge) -> str:
    """One line that says what is merged, for the place of the Checkpoint field."""
    return t(
        "Temporary merge: {models}, {method}, {weights}. Nothing is saved.",
        models=" + ".join(Path(model).name for model in merge.models),
        method=method_label(merge.method),
        weights=_weights_text(merge),
    )


def merge_stem(merge: TemporaryMerge) -> str:
    """The model part of the names of the images, as `generate` names them: merge_ and A."""
    return f"merge_{Path(merge.models[0]).stem}"
