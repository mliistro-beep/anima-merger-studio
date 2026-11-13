"""Are the files epochs of one training? The checks that come from the files (headers only).

- Same generation, WITHOUT remapping: a LoRA of another generation is not an epoch of the others
  (`EpochsNotComparable`); the epochs are never moved in memory.
- Same set of trained modules: the first difference is named with the files that have and miss
  it (`EpochsNotComparable`). Ranks may differ.
- Different `ss_session_id` or `ss_training_started_at`: a warning (probable): a training that
  was stopped and resumed may change them, so the files may still be epochs of one training.
- Different training names (`ss_output_name`, else the file name without its `-0000NN` suffix):
  a warning (probable) that names them; a folder is grouped by this name already, so this
  matters when the files are given one by one.
"""

from collections.abc import Sequence

from anima_merger.core.analyze_types import shown_name
from anima_merger.core.compat_epochs_meta import EpochMeta
from anima_merger.core.compat_errors import EpochsNotComparable
from anima_merger.core.lora_merge_prepare import PreparedMerge
from anima_merger.core.safety_types import Code, Finding, Reliability, warning

_SHOWN_NAMES = 5


def _module_names(prepared: PreparedMerge, index: int) -> frozenset[str]:
    parsed = prepared.loras[index].source.parsed
    return frozenset(m.target.module for m in (*parsed.modules, *parsed.text_encoder_modules))


def _check_generation(prepared: PreparedMerge, metas: Sequence[EpochMeta]) -> None:
    blocks = [item.made_for for item in prepared.loras]
    if len(set(blocks)) == 1:
        return
    listed = ", ".join(f"{m.name!r} ({b} blocks)" for m, b in zip(metas, blocks, strict=True))
    raise EpochsNotComparable(
        f"the files were made for different generations of Anima: {listed}. A LoRA of another "
        "generation is not an epoch of the same training (it is not moved to the other "
        "generation here). Give only files of one training"
    )


def _check_modules(prepared: PreparedMerge, metas: Sequence[EpochMeta]) -> None:
    first = _module_names(prepared, 0)
    for index in range(1, len(metas)):
        other = _module_names(prepared, index)
        if other == first:
            continue
        module = sorted(first ^ other)[0]
        owner, lacking = (metas[0], metas[index]) if module in first else (metas[index], metas[0])
        raise EpochsNotComparable(
            f"the module {module!r} is trained in {owner.name!r} but not in {lacking.name!r}, so "
            "they are not epochs of the same training (an epoch trains the same modules). "
            "Give only files of one training"
        )


def _session_findings(metas: Sequence[EpochMeta]) -> tuple[Finding, ...]:
    sessions = {m.session_id for m in metas if m.session_id is not None}
    starts = {m.started_at for m in metas if m.started_at is not None}
    if len(sessions) <= 1 and len(starts) <= 1:
        return ()
    return (
        warning(
            Code.EPOCHS_DIFFERENT_SESSION,
            "the files do not all have the same training session or start time. They may come "
            "from different trainings, or from one training that was stopped and resumed (a "
            "resumed training may change them). If they are not from one training, the "
            "comparison means little: check the files",
            Reliability.PROBABLE,
        ),
    )


def _name_findings(metas: Sequence[EpochMeta]) -> tuple[Finding, ...]:
    names = sorted({m.output_name or m.stem for m in metas})
    if len(names) <= 1:
        return ()
    listed = ", ".join(repr(shown_name(name)) for name in names[:_SHOWN_NAMES])
    more = len(names) - _SHOWN_NAMES
    return (
        warning(
            Code.EPOCHS_DIFFERENT_NAMES,
            f"the files do not have the same training name ({listed}"
            f"{f' and {more} more' if more > 0 else ''}). The comparison only makes sense for "
            "epochs of one training: check that these are the files you mean, or give only the "
            "epochs of one training",
            Reliability.PROBABLE,
        ),
    )


def check_same_training(prepared: PreparedMerge, metas: Sequence[EpochMeta]) -> tuple[Finding, ...]:
    """Raise EpochsNotComparable when the files cannot be epochs of one training, else the
    findings (a different session, different training names). `metas` are in the order of
    `prepared.loras`."""
    _check_generation(prepared, metas)
    _check_modules(prepared, metas)
    return (*_session_findings(metas), *_name_findings(metas))
