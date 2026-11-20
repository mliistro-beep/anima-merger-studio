"""What the Compatibility page shows of an epoch comparison besides the text report: the epochs
worth a preview, the signs of overcooking, each with its reliability label, and the heat map of
the shares per block, epoch by epoch.

A candidate with a strength says the value to use as the strength of that LoRA in Krita or
ComfyUI (no button: decided with the user, the value is all there is to take). The sentences of
the core stay in English, like the report; the words around them are translated.
"""

from collections.abc import Callable

from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from anima_merger.cli_op_format import RELIABILITY_LABELS
from anima_merger.core.compat_epochs_types import EpochCandidate
from anima_merger.i18n import t
from anima_merger.ui.widgets.heatmap_view import HeatmapView
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.viewmodel.epochs_run import EpochsResult


def _heading(text: str, help_key: str, language: Callable[[], str]) -> QWidget:
    host = QWidget()
    row = QHBoxLayout(host)
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(plain_label(text, bold=True))
    row.addWidget(HelpButton(help_key, language))
    row.addStretch(1)
    return host


class EpochsResultView(QWidget):
    def __init__(self, language: Callable[[], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.candidates_label = plain_label(wrap=True)
        self.signals_label = plain_label(wrap=True)
        self.heatmap_view = HeatmapView()
        self.no_map_label = plain_label(wrap=True)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(
            _heading(t("Epochs worth a preview"), "compat.limit.epochs-result", language)
        )
        column.addWidget(self.candidates_label)
        column.addWidget(plain_label(t("Signs of overcooking"), bold=True))
        column.addWidget(self.signals_label)
        column.addWidget(_heading(t("Heat map of the epochs"), "compat.limit.epochs-map", language))
        column.addWidget(self.heatmap_view)
        column.addWidget(self.no_map_label)
        self.set_result(None)

    def set_result(self, result: EpochsResult | None) -> None:
        self.setVisible(result is not None)
        if result is None:
            for label in (self.candidates_label, self.signals_label, self.no_map_label):
                label.clear()
            self.heatmap_view.set_heatmap(None)
            return
        report = result.report
        candidates = [
            self._candidate_text(number, item, result.labels)
            for number, item in enumerate(report.candidates, start=1)
        ]
        self.candidates_label.setText(
            "\n".join(candidates) if candidates else t("None: no epoch met the rules.")
        )
        signals = [
            t(
                "[{label}] {text}",
                label=RELIABILITY_LABELS[signal.reliability],
                text=signal.text,
            )
            for signal in report.signals
        ]
        self.signals_label.setText(
            "\n".join(signals) if signals else t("None: no sign of overcooking was found.")
        )
        self.heatmap_view.set_heatmap(result.heatmap)
        self.heatmap_view.setVisible(result.heatmap is not None)
        self.no_map_label.setText(
            t("No heat map: {reason}", reason=result.no_map) if result.no_map else ""
        )

    @staticmethod
    def _candidate_text(number: int, item: EpochCandidate, labels: tuple[str, ...]) -> str:
        text = t(
            "{number}. [{label}] {name} (epoch {epoch}): {reason}",
            number=number,
            label=RELIABILITY_LABELS[item.reliability],
            name=item.name,
            epoch=labels[item.position],
            reason=item.reason,
        )
        if item.suggested_strength is None:
            return text
        return (
            text
            + " "
            + t(
                "Strength to use for it in Krita or ComfyUI: {strength}.",
                strength=f"{item.suggested_strength:.2f}",
            )
        )
