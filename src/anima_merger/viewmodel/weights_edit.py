"""The state behind the block weights widget: the sliders and the compact text stay in sync.

`WeightsEdit` is immutable: every change returns a new state. The text is the CLI `--weights`
syntax, read by `parse_weights` and written by `format_weights` (no second parser). The sliders
show the weight of every group of `profile.block_order` (block, else range, else global). A text
that does not parse leaves the last valid weights in place and gives the parser's message; the
component factors and single tensors live in the text only.
"""

from dataclasses import dataclass, replace
from typing import Final

from anima_merger.core.arch import ArchProfile
from anima_merger.core.weights import MAX_WEIGHT, BlockWeights, WeightsError
from anima_merger.core.weights_options import DEFAULT_GLOBAL_WEIGHT
from anima_merger.core.weights_presets import preset_weights
from anima_merger.core.weights_text import format_weights, parse_weights
from anima_merger.i18n import N_, t

NEUTRAL_TEXT: Final = DEFAULT_GLOBAL_WEIGHT
SLIDER_MIN: Final = -MAX_WEIGHT  # the same limits as the command line
SLIDER_MAX: Final = MAX_WEIGHT
SLIDER_STEP: Final = 0.05
SLIDER_DECIMALS: Final = 3
REPLACED_NOTE: Final = N_(
    "The text was replaced by the last valid weights, so what you see is what is used."
)
_BLOCK_PREFIX: Final = "blocks."


def slider_label(profile: ArchProfile, name: str) -> str:
    """The short label of a slider: the block number, or the name of an extra group."""
    if name.startswith(_BLOCK_PREFIX) and name in profile.block_order:
        return name.removeprefix(_BLOCK_PREFIX)
    return name


@dataclass(frozen=True)
class WeightsEdit:
    """The weights being edited, their text, and why the last change was not applied (or a
    notice), None when it was."""

    weights: BlockWeights
    text: str
    message: str | None = None
    may_be_empty: bool = False  # an empty text means "no weights given yet" (the Merge page)

    @classmethod
    def initial(cls, profile: ArchProfile) -> "WeightsEdit":
        return cls(parse_weights(profile, NEUTRAL_TEXT), NEUTRAL_TEXT)

    @classmethod
    def empty(cls, profile: ArchProfile) -> "WeightsEdit":
        """No weights given yet: the text is empty and the sliders show the neutral value.
        For a merge, where a weight of 1 everywhere would silently give model B."""
        return cls(parse_weights(profile, NEUTRAL_TEXT), "", may_be_empty=True)

    @property
    def profile(self) -> ArchProfile:
        return self.weights.profile

    def slider_values(self) -> tuple[float, ...]:
        """The weight of every slider, in the order of `profile.block_order`."""
        return tuple(self.weights.group_weight(name) for name in self.profile.block_order)

    def with_slider(self, index: int, value: float) -> "WeightsEdit":
        """The state with one slider moved; refused values keep the state and say why."""
        name = self.profile.block_order[index]
        try:
            return self._from_weights(self.weights.with_block(name, value), self.may_be_empty)
        except WeightsError as problem:
            return replace(self, message=str(problem))

    def with_text(self, text: str) -> "WeightsEdit":
        """The state for a text typed or pasted; one that does not parse keeps the old state.
        Where the editor may be empty, an empty text is the empty state."""
        if self.may_be_empty and not text.strip():
            return WeightsEdit.empty(self.profile)
        try:
            weights = parse_weights(self.profile, text)
        except WeightsError as problem:
            return replace(self, message=str(problem))
        return WeightsEdit(weights, text, may_be_empty=self.may_be_empty)

    def with_text_on_leave(self, text: str) -> "WeightsEdit":
        """Like `with_text`, for a field that was left: a text that does not parse is replaced
        by the last valid weights, and the message says so."""
        new = self.with_text(text)
        if new.message is None:
            return new
        return replace(new, message=f"{new.message} {t(REPLACED_NOTE)}")

    def with_preset(self, name: str, *, low: float = 0.0, high: float = 1.0) -> "WeightsEdit":
        """Every slider set by a preset between `low` and `high`."""
        try:
            return self._from_weights(
                preset_weights(self.profile, name, low=low, high=high), self.may_be_empty
            )
        except WeightsError as problem:
            return replace(self, message=str(problem))

    def for_profile(self, profile: ArchProfile) -> "WeightsEdit":
        """The same text for another block count; when it does not fit, the neutral weights
        and a notice that says so."""
        if profile is self.profile:
            return self
        if self.may_be_empty and not self.text:
            return WeightsEdit.empty(profile)
        try:
            return WeightsEdit(
                parse_weights(profile, self.text), self.text, may_be_empty=self.may_be_empty
            )
        except WeightsError:
            if self.may_be_empty:
                neutral = WeightsEdit.empty(profile)
            else:
                neutral = WeightsEdit.initial(profile)
            return replace(
                neutral,
                message=t(
                    "The weights were reset to {neutral} because the text did not fit the "
                    "model with {blocks} blocks. Write them again if you still need them.",
                    neutral=NEUTRAL_TEXT,
                    blocks=profile.block_count,
                ),
            )

    @staticmethod
    def _from_weights(weights: BlockWeights, may_be_empty: bool = False) -> "WeightsEdit":
        return WeightsEdit(weights, format_weights(weights), may_be_empty=may_be_empty)
