"""The axes of a temporary merge in the Grid mode of the Preview page: their rules, in the words
of the page, and what they change in the merge the command gets (no Qt).

A weight axis sets one global weight for the whole merge, so the weights of the Merge page are
left out of the command. A preset axis replaces a preset only; when the preset of the Merge page
is one that does not use the lower value (`flat`), the lower value written there still holds for
the presets of the axis that use it.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import Final

from anima_merger.cli_merge_usage import preset_ignores_low
from anima_merger.core.methods_registry import METHODS
from anima_merger.core.weights_names import MAX_WEIGHT
from anima_merger.core.weights_presets import PRESETS
from anima_merger.i18n import N_, t
from anima_merger.preview.grid_axes import MERGE_NAMES, Axis
from anima_merger.viewmodel.merge_choices import method_label, models_range
from anima_merger.viewmodel.preview_form import InvalidPreviewForm
from anima_merger.viewmodel.preview_merge import TemporaryMerge, weight_flags

_DEFAULT_HIGH: Final = 1.0  # the upper value of a preset when none is given

# What a weight option of the merge is, in the words of the Merge page.
_GIVEN_WEIGHTS: Final = {
    "--weights": N_("the weights written on the Merge page"),
    "--random-seed": N_("the random weights of the Merge page"),
}


def axis_problem(flag: str, text: str) -> InvalidPreviewForm:
    """The problem of an axis (`x`, `y` or `z`), on its field."""
    return InvalidPreviewForm(text, f"axis-{flag}")


def _axis_of(axes: Sequence[Axis], name: str) -> Axis | None:
    return next((axis for axis in axes if axis.name == name), None)


# -- what the axes change in the merge -------------------------------------------------------


def _preset_with_low(merge: TemporaryMerge, axes: Sequence[Axis]) -> str | None:
    """The first preset of a preset axis that uses the lower value the preset of the merge does
    not use; None when there is no such value, axis or preset."""
    axis = _axis_of(axes, "preset")
    if axis is None or merge.unused_low is None:
        return None
    known = (value for value in axis.values if value in PRESETS)
    return next((value for value in known if not preset_ignores_low(PRESETS[value])), None)


def merge_for_axes(merge: TemporaryMerge, axes: Sequence[Axis]) -> TemporaryMerge:
    """The merge the command gets with these axes: without weights when a weight axis sets them,
    and with the lower value of the Merge page when the presets of an axis use it. The command
    takes a lower value only with a preset that uses it, so the first such preset of the axis is
    given: the axis replaces it in every image."""
    if _axis_of(axes, "weight") is not None:
        return replace(merge, weights=None)
    preset = _preset_with_low(merge, axes)
    if preset is None or merge.weights is None:
        return merge
    return replace(merge, weights=replace(merge.weights, preset=preset, low=merge.unused_low))


def merge_axis_notes(merge: TemporaryMerge | None, axes: Sequence[Axis]) -> tuple[str, ...]:
    """What the page says about weights of the Merge page that these axes change."""
    if merge is None:
        return ()
    if _axis_of(axes, "weight") is not None:
        if merge.weights is None:
            return ()
        return (
            t(
                "The weights of the Merge page are not used in this grid: the weight axis gives "
                "one global weight to the whole merge."
            ),
        )
    if _preset_with_low(merge, axes) is None:
        return ()
    return (
        t(
            "The lower value of the Merge page, {low}, holds for the presets of the axis that "
            "use one.",
            low=f"{merge.unused_low:g}",
        ),
    )


# -- the rules -------------------------------------------------------------------------------


def _check_source(merge: TemporaryMerge | None, axes: Sequence[Axis]) -> None:
    """An axis left from the other source: a checkpoint axis with a merge, or an axis of the
    merge without one."""
    for axis in axes:
        if axis.name == "model" and merge is not None:
            text = t(
                "{axis} changes the checkpoint, but the images come from a temporary merge. "
                "Choose another axis, or press Use a checkpoint.",
                axis=axis.flag.upper(),
            )
            raise axis_problem(axis.flag, text)
        if axis.name in MERGE_NAMES and merge is None:
            text = t(
                "{axis} changes a temporary merge, but the images come from a checkpoint. Choose "
                "another axis, or press Try in the Preview on the Merge page.",
                axis=axis.flag.upper(),
            )
            raise axis_problem(axis.flag, text)


def _check_methods(merge: TemporaryMerge, axes: Sequence[Axis]) -> None:
    """Each method of a method axis takes the models of the merge, and has weights: those of
    the merge, or those of a weight or preset axis."""
    axis = _axis_of(axes, "method")
    if axis is None:
        return
    count = len(merge.models)
    from_axis = any(_axis_of(axes, name) is not None for name in ("weight", "preset"))
    for method in axis.values:
        low, high = models_range(method)
        if not low <= count <= high:
            text = t(
                "{axis}: the method {method} merges from {low} to {high} models, and the "
                "temporary merge has {count}. Remove it from the axis, or change the models on "
                "the Merge page.",
                axis=axis.flag.upper(),
                method=method_label(method),
                low=low,
                high=high,
                count=count,
            )
            raise axis_problem(axis.flag, text)
        if METHODS[method].needs_weights and merge.weights is None and not from_axis:
            text = t(
                "{axis}: the method {method} needs weights, and the temporary merge gives none. "
                "Add a weight or preset axis, or choose the weights on the Merge page.",
                axis=axis.flag.upper(),
                method=method_label(method),
            )
            raise axis_problem(axis.flag, text)


def _check_preset(merge: TemporaryMerge, axes: Sequence[Axis]) -> None:
    """A preset axis replaces a preset only, and not together with a weight axis."""
    axis = _axis_of(axes, "preset")
    if axis is None:
        return
    if _axis_of(axes, "weight") is not None:
        text = t(
            "{axis}: both the weight axis and the preset axis set the weights of the merge. Use "
            "the weight axis or the preset axis, not both.",
            axis=axis.flag.upper(),
        )
        raise axis_problem(axis.flag, text)
    refused = [flag for flag in weight_flags(merge) if flag in _GIVEN_WEIGHTS]
    if refused:
        text = t(
            "{axis}: the preset axis replaces the preset of the merge, but the merge has "
            "{given}. Choose a preset there (any one: the axis replaces it) and "
            "press Try in the Preview again, or choose another axis.",
            axis=axis.flag.upper(),
            given=t(_GIVEN_WEIGHTS[refused[0]]),
        )
        raise axis_problem(axis.flag, text)


def _check_low(merge: TemporaryMerge, axes: Sequence[Axis]) -> None:
    """A lower value the preset of the merge did not use was not checked by the Merge page."""
    axis = _axis_of(axes, "preset")
    low, choice = merge.unused_low, merge.weights
    if axis is None or low is None or choice is None or _preset_with_low(merge, axes) is None:
        return
    high = _DEFAULT_HIGH if choice.high is None else choice.high
    if not -MAX_WEIGHT <= low <= high:
        text = t(
            "{axis}: the lower value of the Merge page, {low}, must be a number from -{maximum} "
            "to the upper value, {high}, for the presets that use it. Change or clear it on the "
            "Merge page (choose a preset that uses it to write there) and press Try in the "
            "Preview again.",
            axis=axis.flag.upper(),
            low=f"{low:g}",
            maximum=f"{MAX_WEIGHT:g}",
            high=f"{high:g}",
        )
        raise axis_problem(axis.flag, text)


def check_merge_axes(merge: TemporaryMerge | None, axes: Sequence[Axis]) -> None:
    """InvalidPreviewForm, on the field of the axis, for the first rule the axes break. The names
    of the methods and presets are known (`preview_grid_form` checks them before)."""
    _check_source(merge, axes)
    if merge is None:
        return
    _check_methods(merge, axes)
    _check_preset(merge, axes)
    _check_low(merge, axes)
