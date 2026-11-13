"""Signals, candidates, advice and the closing reminder of the text of `compat --epochs`.

Every judgement carries the reliability label the core gave it. A candidate that has a strength
gets a ready option, numbers only: `--strength 0.53`, with where to use it.
"""

from collections.abc import Sequence

from anima_merger.cli_compat_epochs_table import quoted
from anima_merger.cli_format import safe_text
from anima_merger.cli_op_format import RELIABILITY_LABELS
from anima_merger.core.compat_epochs_candidates import CAUTION
from anima_merger.core.compat_epochs_types import EpochsReport
from anima_merger.core.safety_types import Reliability

_NO_SIGNAL = (
    "Signals: none (no sign of overcooking was measured; this is not a promise about the "
    "images: see the reminder at the end)"
)


def signal_lines(report: EpochsReport) -> list[str]:
    """The signs of overcooking, or a plain sentence when there is none."""
    if not report.signals:
        return [_NO_SIGNAL]
    return [
        f"Signals ({len(report.signals)}):",
        *(
            f"  - [{RELIABILITY_LABELS[signal.reliability]}] {safe_text(signal.text)}"
            for signal in report.signals
        ),
    ]


_WITH_WEIGHTS = (
    "     This strength was computed with your --weights and holds together with them: use the "
    "same --weights with it."
)


def _shown_reason(reason: str) -> str:
    """The reason of a candidate without the sentence the note under the candidates (and the
    reminder) already say: the known `CAUTION` at the end, if it is there."""
    return safe_text(reason.removesuffix(CAUTION).rstrip())


def candidate_lines(
    report: EpochsReport, labels: Sequence[str], *, weighted: bool = False
) -> list[str]:
    """The epochs worth a preview, with the ready strength when they have one; `weighted` is
    True when --weights changes the weights, which the strength was computed with."""
    if not report.candidates:
        lines = ["Candidates: none (no epoch met the rules of the candidates)"]
    else:
        lines = ["Candidates (epochs worth a preview):"]
    for number, item in enumerate(report.candidates, start=1):
        name = quoted(item.name)
        lines.append(
            f"  {number}. [{RELIABILITY_LABELS[item.reliability]}] {name} "
            f"({labels[item.position]}): {_shown_reason(item.reason)}"
        )
        if item.suggested_strength is not None:
            lines += [
                f"     To use it, put the strength after the --lora of {name} in 'lora-merge' "
                "or 'bake', or use it as the strength of that LoRA in Krita or ComfyUI:",
                f"     ready to use: --strength {item.suggested_strength:.2f}",
            ]
            if weighted:
                lines.append(_WITH_WEIGHTS)
    return [*lines, f"  {report.candidates_note}"]


def advice_lines(report: EpochsReport) -> list[str]:
    """What not to do with epochs of one LoRA."""
    return ["Advice:", f"  {report.advice}"]


def reminder_lines() -> list[str]:
    """What the numbers are worth: the closing words of every report."""
    return [
        "Reminder:",
        f"  The numbers of the table are {RELIABILITY_LABELS[Reliability.CERTAIN]} (they are "
        "computed on the weights); the signals and the candidates are "
        f"{RELIABILITY_LABELS[Reliability.TO_VERIFY]}, the thresholds are a first calibration, "
        f"and the strength column is {RELIABILITY_LABELS[Reliability.PROBABLE]}.",
        "  Weights do not tell the quality of the images: generate previews of the candidate "
        "epochs, and of the final one, before choosing.",
    ]
