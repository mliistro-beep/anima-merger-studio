"""The three inputs of a rank and its rule, the same on the Merge LoRA and Resize LoRA pages.

A rank field, the rank method and the number of the method. Each page puts them in its own rows
(with its own help cards and its own rule about when each is on); this builds the widgets, names
them for a screen reader and announces a change through `on_change`. Nothing here decides what a
value means: that is `viewmodel.rank_numbers`.
"""

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtWidgets import QLineEdit

from anima_merger.i18n import N_, t
from anima_merger.ui.widgets.choice_combo import ChoiceCombo
from anima_merger.viewmodel.rank_numbers import RANK_METHODS

_PARAM_PLACEHOLDER = N_("The number the method needs, for example 0.95")


@dataclass(frozen=True)
class RankRuleWidgets:
    rank_edit: QLineEdit
    method_combo: ChoiceCombo
    param_edit: QLineEdit


def make_rank_rule_widgets(
    rank_placeholder: str, on_change: Callable[..., None]
) -> RankRuleWidgets:
    """The widgets, with `rank_placeholder` (already translated) in the rank field."""
    rank_edit = QLineEdit()
    rank_edit.setAccessibleName(t("Rank"))
    rank_edit.setPlaceholderText(rank_placeholder)
    rank_edit.textChanged.connect(on_change)
    method_combo = ChoiceCombo([(method, method) for method in RANK_METHODS], t("Rank method"))
    method_combo.currentIndexChanged.connect(on_change)
    param_edit = QLineEdit()
    param_edit.setAccessibleName(t("Number of the method"))
    param_edit.setPlaceholderText(t(_PARAM_PLACEHOLDER))
    param_edit.textChanged.connect(on_change)
    return RankRuleWidgets(rank_edit, method_combo, param_edit)
