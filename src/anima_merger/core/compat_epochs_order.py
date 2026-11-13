"""The order of the epochs of one training, from the training metadata and the file names.

The first criterion that EVERY file has is used, in this order:

1. `ss_epoch` (the epoch number the training tool wrote). When every file also has `ss_steps`,
   the files are sorted by (epoch, steps), so the files a training saves every N steps (several
   per epoch) are accepted; a file that lacks the step count makes the epoch alone the key;
2. `ss_steps` (the step count);
3. the `-0000NN` suffix of the file name; the one file without a suffix is the final one and
   goes last (two files without a suffix cannot be ordered this way);
4. the order the caller gave, with a warning: nothing in the files says which is first.

A criterion that only some files have is skipped, so a file with a damaged value never orders
the others by guess. Two files with the same key of the criterion used (the same epoch AND the
same steps when both are used) are refused (`DuplicateEpoch`): one of them is a copy, or they are
not from one training. When the order comes from `ss_epoch` and every file has steps but the
steps do not increase along it, a warning says so (a resumed training, or files of different
trainings): the growth per step is then not reliable. No tensor data is read: the facts come
from `core.compat_epochs_meta`.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from anima_merger.core.compat_epochs_meta import EpochMeta
from anima_merger.core.compat_errors import DuplicateEpoch
from anima_merger.core.safety_types import Code, Finding, Reliability, warning

CRITERION_EPOCH = "ss_epoch"
CRITERION_STEPS = "ss_steps"
CRITERION_SUFFIX = "file_suffix"
CRITERION_GIVEN = "given_order"

_AFTER_ALL = 10**18  # the key of the final file, the one without a suffix


@dataclass(frozen=True)
class EpochOrder:
    """`indexes` are positions in the list given, in epoch order."""

    indexes: tuple[int, ...]
    criterion: str
    findings: tuple[Finding, ...]


def _suffix_key(meta: EpochMeta) -> int:
    return _AFTER_ALL if meta.suffix is None else meta.suffix


def _suffix_usable(metas: Sequence[EpochMeta]) -> bool:
    return sum(1 for m in metas if m.suffix is None) <= 1


def _sort_by(
    metas: Sequence[EpochMeta],
    key: Callable[[EpochMeta], tuple[int, ...]],
    what: tuple[str, Callable[[tuple[int, ...]], str]],
) -> tuple[int, ...]:
    order = sorted(range(len(metas)), key=lambda i: key(metas[i]))
    for before, after in zip(order, order[1:], strict=False):
        if key(metas[before]) == key(metas[after]):
            noun, describe = what
            raise DuplicateEpoch(
                f"{metas[before].name!r} and {metas[after].name!r} have the same {noun} "
                f"({describe(key(metas[before]))}). "
                "One may be a copy of the other, or they are not from one training. Remove "
                "the copy, or give only files of one training"
            )
    return tuple(order)


def _steps_findings(metas: Sequence[EpochMeta], order: Sequence[int]) -> tuple[Finding, ...]:
    """A warning for the first two consecutive epochs whose steps do not rise."""
    for before, after in zip(order, order[1:], strict=False):
        a, b = metas[before], metas[after]
        if a.steps is None or b.steps is None or b.steps > a.steps:
            continue
        return (
            warning(
                Code.EPOCHS_STEPS_NOT_RISING,
                f"the step counts do not increase with the epoch: {a.name!r} is epoch {a.epoch} "
                f"at {a.steps} steps and {b.name!r} is epoch {b.epoch} at {b.steps} steps. The "
                "files may come from different trainings, or from one training that was resumed, "
                "so the growth per step is not reliable and the growth is given per epoch. Check "
                "that the files are of one training",
                Reliability.PROBABLE,
            ),
        )
    return ()


def _order_by_epoch(metas: Sequence[EpochMeta]) -> EpochOrder:
    if all(m.steps is not None for m in metas):
        order = _sort_by(
            metas,
            lambda m: (m.epoch or 0, m.steps or 0),
            ("epoch and step count", lambda k: f"epoch {k[0]}, {k[1]} steps"),
        )
        return EpochOrder(order, CRITERION_EPOCH, _steps_findings(metas, order))
    order = _sort_by(metas, lambda m: (m.epoch or 0,), ("epoch", lambda k: f"epoch {k[0]}"))
    return EpochOrder(order, CRITERION_EPOCH, ())


def order_epochs(metas: Sequence[EpochMeta]) -> EpochOrder:
    """The order of the epochs; see the module text. Raises DuplicateEpoch."""
    if all(m.epoch is not None for m in metas):
        return _order_by_epoch(metas)
    if all(m.steps is not None for m in metas):
        order = _sort_by(
            metas, lambda m: (m.steps or 0,), ("step count", lambda k: f"{k[0]} steps")
        )
        return EpochOrder(order, CRITERION_STEPS, ())
    if _suffix_usable(metas):
        order = _sort_by(
            metas,
            lambda m: (_suffix_key(m),),
            ("number in the name", lambda k: f"suffix -{k[0]:06d}"),
        )
        return EpochOrder(order, CRITERION_SUFFIX, ())
    note = warning(
        Code.EPOCHS_ORDER_GIVEN,
        "the files have no epoch number, step count or numbered name that every one of them "
        "shares, so the epochs are taken in the order you gave. If that is not the order of "
        "training, the growth and the candidates are wrong: give the files first to last",
    )
    return EpochOrder(tuple(range(len(metas))), CRITERION_GIVEN, (note,))
