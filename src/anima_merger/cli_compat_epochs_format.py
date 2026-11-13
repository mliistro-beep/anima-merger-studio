"""The text of `compat --epochs`, as plain strings.

Sections in order: header (training, number of epochs, the criterion of the order, the model, the
unit of the growth said once), the legend of the files, the table of the epochs, the blocks, the
components, the signals, the candidates, the advice, the findings, the modules that could not be
measured and a closing reminder. Everything that comes from a file goes through `safe_text`.
"""

from anima_merger.cli_compat_advice import findings_section, module_problem_lines
from anima_merger.cli_compat_epochs_advice import (
    advice_lines,
    candidate_lines,
    reminder_lines,
    signal_lines,
)
from anima_merger.cli_compat_epochs_blocks import block_lines, component_lines
from anima_merger.cli_compat_epochs_table import epoch_labels, legend_lines, table_lines
from anima_merger.cli_format import safe_text
from anima_merger.core.compat_epochs_order import (
    CRITERION_EPOCH,
    CRITERION_GIVEN,
    CRITERION_STEPS,
    CRITERION_SUFFIX,
)
from anima_merger.core.compat_epochs_types import GROWTH_PER_1000_STEPS, EpochsReport
from anima_merger.core.safety_types import Code

ORDER_TEXTS = {
    CRITERION_EPOCH: "by the epoch number the training tool wrote in each file (ss_epoch)",
    CRITERION_STEPS: (
        "by the step count the training tool wrote in each file (ss_steps), because not every "
        "file has an epoch number"
    ),
    CRITERION_SUFFIX: (
        "by the number at the end of the file names (-000001); the file without a number is "
        "the final epoch"
    ),
    CRITERION_GIVEN: (
        "in the order you gave the files: nothing in the files says which is first, so check "
        "that order (a wrong one makes the growth and the candidates wrong)"
    ),
}
_GROWTH = "  Growth: the change of the norm from the previous epoch, "
GROWTH_PER_1000 = f"{_GROWTH}per 1000 steps (every epoch has its step count)"
GROWTH_PER_EPOCH = (
    f"{_GROWTH}per epoch: the steps are not known for every epoch or do not increase, so an "
    "epoch is counted as about 1000 steps"
)
GROWTH_UNDEFINED = "  Growth: not defined (an epoch before has no update to grow from)"


def _growth_line(report: EpochsReport) -> str:
    units = {row.growth_unit for row in report.epochs} - {None}
    if not units:
        return GROWTH_UNDEFINED
    return GROWTH_PER_1000 if GROWTH_PER_1000_STEPS in units else GROWTH_PER_EPOCH


def _what(report: EpochsReport, training: str | None) -> str:
    """What is compared: the files are not called epochs of one LoRA when their training names
    differ (the finding says which); a different session alone may be a resumed training."""
    count = len(report.epochs)
    if any(finding.code is Code.EPOCHS_DIFFERENT_NAMES for finding in report.findings):
        return (
            f"{count} files whose training names differ, so they may not be epochs of one LoRA "
            "(see Findings)"
        )
    if training is not None:
        return f"{count} epochs of the training '{safe_text(training)}'"
    return f"{count} epochs of one LoRA (the name of the training is not known)"


def header_lines(report: EpochsReport, training: str | None) -> list[str]:
    """What was compared, in which order, on which model, and what the growth is."""
    return [
        f"Epoch comparison: {_what(report, training)}",
        f"  Order: {ORDER_TEXTS[report.criterion]}",
        f"  Model: {report.target_blocks} blocks, {report.modules_measured} modules measured",
        _growth_line(report),
    ]


def epochs_lines(
    report: EpochsReport, training: str | None = None, *, weighted: bool = False
) -> list[str]:
    """Every section of the report in order; `training` is its name when it is known and
    `weighted` is True when the block weights given change the weights of the epochs."""
    sections = (
        header_lines(report, training),
        legend_lines(report),
        table_lines(report),
        block_lines(report),
        component_lines(report),
        signal_lines(report),
        candidate_lines(report, epoch_labels(report), weighted=weighted),
        advice_lines(report),
        findings_section(report.findings),
        module_problem_lines(report.problems),
        reminder_lines(),
    )
    shown = [section for section in sections if section]
    return [
        line for number, section in enumerate(shown) for line in ([""] if number else []) + section
    ]
