"""Which of the lower and upper values count for the weights the form asks for (no Qt).

The two values shape a preset or random weights; typed weights have none. A field that cannot
count is switched off by the page, with the reason in one line, so the user is never left
wondering why typing there changes nothing.
"""

from dataclasses import dataclass

from anima_merger.cli_merge_usage import preset_ignores_low
from anima_merger.core.weights_presets import PRESETS
from anima_merger.i18n import N_, t
from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource

_NO_PRESET = N_(
    "Choose a preset first: the lower and upper values only shape a preset (or random weights)."
)
_IGNORES_LOW = N_(
    "The preset {name} gives the same value to every block, so only the upper value counts "
    "and the lower value is not used."
)


@dataclass(frozen=True)
class BoundsState:
    applies: bool  # False: the weights are typed, there are no bounds at all
    low_enabled: bool
    high_enabled: bool
    reason: str  # one line on why a value is off, or ""
    reason_in_simple_mode: (
        bool  # whether the reason still makes sense when the lower value is hidden
    )


_NOT_APPLICABLE = BoundsState(False, False, False, "", False)


def bounds_state(form: MergeForm) -> BoundsState:
    """What the lower and upper value do for `form`."""
    if form.source is WeightsSource.MANUAL:
        return _NOT_APPLICABLE
    if form.source is WeightsSource.RANDOM:
        return BoundsState(True, True, True, "", False)
    name = form.preset.strip()
    if not name:
        return BoundsState(True, False, False, t(_NO_PRESET), True)
    if name in PRESETS and preset_ignores_low(PRESETS[name]):
        return BoundsState(True, False, True, t(_IGNORES_LOW, name=name), False)
    return BoundsState(True, True, True, "", False)
