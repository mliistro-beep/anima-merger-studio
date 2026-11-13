"""Put the measured modules together into an `EpochsReport` (no torch).

The problems met while measuring become findings here: a summary of the modules left out (each
module counted once, however many epochs have a problem in it), one for the base tensors that
could not be read, and one per epoch file with problems that says how many of ITS modules were
left out (a diverged epoch shows as one file with most of its modules). When no module of the DiT
is left, `require_dit_measured` raises `NoModulesMeasured` instead of an empty report.
"""

from collections.abc import Sequence

from anima_merger.core.compat_epochs_candidates import pick_candidates
from anima_merger.core.compat_epochs_meta import EpochMeta
from anima_merger.core.compat_epochs_rows import epoch_rows
from anima_merger.core.compat_epochs_run import EpochsMeasured
from anima_merger.core.compat_epochs_signals import find_signals
from anima_merger.core.compat_epochs_sums import (
    block_rows,
    component_rows,
    energy_per_epoch,
    relative_to_base,
    sum_modules,
    top_growing,
)
from anima_merger.core.compat_epochs_types import ADVICE, CANDIDATES_NOTE, EpochsReport
from anima_merger.core.compat_errors import NoModulesMeasured
from anima_merger.core.compat_plan import Task
from anima_merger.core.compat_run import BASE_PROBLEM_INDEX
from anima_merger.core.compat_types import ModuleProblem
from anima_merger.core.lora_findings import unique_findings
from anima_merger.core.safety_types import Code, Finding, warning

_SHOWN_PROBLEMS = 3
_CAUSE = "NaN or infinite numbers, or numbers too large to measure"


def _shown(problems: Sequence[ModuleProblem]) -> str:
    return "; ".join(f"{p.name}: {p.module}: {p.problem}" for p in problems[:_SHOWN_PROBLEMS])


def _file_names(problems: Sequence[ModuleProblem]) -> list[str]:
    """The files (not the base) with a problem, once each, in epoch order."""
    by_epoch = {p.lora: p.name for p in problems if p.lora != BASE_PROBLEM_INDEX}
    return [by_epoch[lora] for lora in sorted(by_epoch)]


def _problem_findings(measured: EpochsMeasured) -> list[Finding]:
    """One summary of the modules left out (each module once, however many epochs have a problem
    in it), one for the base tensors, and one warning per epoch file with problems."""
    in_files = [p for p in measured.problems if p.lora != BASE_PROBLEM_INDEX]
    in_base = [p for p in measured.problems if p.lora == BASE_PROBLEM_INDEX]
    found = []
    if in_files:
        found.append(
            warning(
                Code.EPOCHS_MODULE_PROBLEM,
                f"{len({p.module for p in in_files})} module(s) could not be measured and were "
                f"left out of every epoch ({_shown(in_files)}). The file may be damaged: "
                "download or save it again",
            )
        )
    if in_base:
        found.append(
            warning(
                Code.EPOCHS_MODULE_PROBLEM,
                f"the base checkpoint tensor of {len({p.module for p in in_base})} module(s) "
                "could not be read, so those modules are left out of the numbers against the "
                f"base ({_shown(in_base)}). The checkpoint may be damaged: download or save it "
                "again",
            )
        )
    for lora in sorted({p.lora for p in in_files}):
        mine = [p for p in in_files if p.lora == lora]
        found.append(
            warning(
                Code.EPOCHS_FILE_PROBLEM,
                f"{mine[0].name}: {len({p.module for p in mine})} of its modules could not be "
                f"measured ({_CAUSE}). They are left out of every epoch, not only of this one, "
                "so the comparison does not cover them. If that is most of its modules, the "
                "training probably diverged at this epoch: run the comparison again without "
                "this file",
            )
        )
    return found


def require_dit_measured(tasks: Sequence[Task], measured: EpochsMeasured) -> None:
    """Raise NoModulesMeasured when the comparison has no module of the DiT to look at."""
    if any(m.info.part == "dit" for m in measured.modules):
        return
    if not any(task.info.part == "dit" for task in tasks):
        raise NoModulesMeasured(
            "the files do not train any module of the DiT (only text encoder modules were "
            "found), so there is nothing to compare. Give LoRAs of the DiT, the part that makes "
            "the images"
        )
    names = _file_names(measured.problems)
    several = len(names) > 1
    listed = ", ".join(repr(name) for name in names)
    raise NoModulesMeasured(
        f"no module of the DiT could be measured: every one of them has a problem ({_CAUSE}) in "
        f"{listed}. The {'files are' if several else 'file is'} probably damaged, or the "
        f"training diverged at {'those epochs' if several else 'that epoch'}: run the "
        f"comparison again without {'them' if several else 'it'}, or save "
        f"{'them' if several else 'it'} again"
    )


def build_epochs_report(
    metas: Sequence[EpochMeta],
    criterion: str,
    target_blocks: int,
    measured: EpochsMeasured,
    findings: Sequence[Finding],
    *,
    base_given: bool,
) -> EpochsReport:
    """The report of the measured modules; `metas` are in epoch order."""
    count = len(metas)
    dit = [m for m in measured.modules if m.info.part == "dit"]
    text = [m for m in measured.modules if m.info.part == "text_encoder"]
    rows = epoch_rows(
        metas, sum_modules(dit, count), energy_per_epoch(text, count), relative_to_base(dit, count)
    )
    blocks = block_rows(dit, count, target_blocks)
    signals = find_signals(rows, blocks, target_blocks)
    return EpochsReport(
        target_blocks=target_blocks,
        criterion=criterion,
        epochs=rows,
        blocks=blocks,
        components=component_rows(dit, count),
        top_growing=top_growing(blocks),
        signals=signals,
        candidates=pick_candidates(rows, signals),
        candidates_note=CANDIDATES_NOTE,
        advice=ADVICE,
        findings=unique_findings([*findings, *_problem_findings(measured)]),
        problems=measured.problems,
        modules_measured=len(measured.modules),
        base_given=base_given,
    )
