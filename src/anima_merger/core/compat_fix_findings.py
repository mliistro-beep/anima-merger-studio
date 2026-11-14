"""The findings and notes of a conflict fix, in plain words (no torch).

Each says what happened and what the user can do, with the reliability of the claim: what is
measured on the weights is certain; the limits that turn a number into a warning (the share of
the LoRA that remains, the rounding) are judgements to verify on Anima
(`core.compat_fix_thresholds`). The functions take plain numbers so that the limits can be
tested at their edges.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from anima_merger.core.compat_fix_request import ALL_DIRECTIONS, INPUT_SIDE, Directions
from anima_merger.core.compat_fix_thresholds import (
    FULL_AMOUNT,
    LOW_REMAINING,
    NO_AMOUNT,
    ROUNDING_COSINE_TOLERANCE,
    SAME_INIT_CHANCE_RATIO,
    SAME_INIT_MIN_SHARE,
    SAME_SEED_MEASURE,
    SHOWN_BLOCKS,
)
from anima_merger.core.compat_fix_types import FixCounts
from anima_merger.core.compat_types import ModuleProblem
from anima_merger.core.messages import message
from anima_merger.core.safety_types import Code, Finding, Reliability, warning

_SHOWN_PROBLEMS = 3
# What happens to a module that is not corrected: its numbers are written as they are, in the
# output precision, so they are converted when the precision of the file differs from the one the
# module is stored in (a file with matrices of mixed types, or a precision chosen by the user).
COPIED = "copied (converted if the precision is different)"
RELIABILITY_NOTE = (
    "The numbers of this report (cosine, overlap, strength and the share of the LoRA that "
    "remains) are measured on the weights and are certain. That the fixed LoRA gives better "
    "images is to verify on Anima: the method (NP-LoRA, arXiv 2511.11051) was published for "
    "SDXL with subject and style LoRAs of rank 8, and the limits used here are judgements that "
    "were not calibrated with Anima images"
)


def _modules(count: int) -> str:
    return f"{count} module" if count == 1 else f"{count} modules"


def _were(count: int) -> str:
    return "was" if count == 1 else "were"


def block_list(blocks: Sequence[int]) -> str:
    """`block 3`, `blocks 1, 3`, or the first ones and `(and N more)`."""
    noun = "block" if len(blocks) == 1 else "blocks"
    shown = ", ".join(str(b) for b in blocks[:SHOWN_BLOCKS])
    more = len(blocks) - SHOWN_BLOCKS
    return f"{noun} {shown}" + (f" (and {more} more)" if more > 0 else "")


def remaining_findings(
    path: Path, total: float | None, blocks: Mapping[int, float | None], side: str
) -> tuple[Finding, ...]:
    """The strong warning when less than `LOW_REMAINING` of the LoRA to fix remains in total, and
    the note of the blocks that are under it (`blocks`: block -> share that remains). `side` is
    the side of the fix: the input side is told to try the output side."""
    found: list[Finding] = []
    if total is not None and total < LOW_REMAINING:
        found.append(
            warning(
                Code.FIX_MOSTLY_ERASED,
                message(
                    path,
                    f"after the fix only {total:.1%} of the update of this LoRA remains, under "
                    f"the limit of {LOW_REMAINING:.0%}: either this LoRA and the reference are "
                    "mostly the same thing (for example two epochs of one training), or they only "
                    "have a lot in common because they were trained from the same starting point "
                    "(for example with the same seed) and the fix removes too much of this LoRA",
                    _erased_advice(side),
                ),
                Reliability.TO_VERIFY,
            )
        )
    low = sorted(b for b, share in blocks.items() if share is not None and share < LOW_REMAINING)
    if low:
        found.append(
            warning(
                Code.FIX_BLOCKS_LOW,
                message(
                    path,
                    f"in {block_list(low)} less than {LOW_REMAINING:.0%} of the update of this "
                    "LoRA remains after the fix",
                    "Lower the amount, or leave these blocks out of the fix with the blocks option",
                ),
                Reliability.TO_VERIFY,
            )
        )
    return tuple(found)


def _erased_advice(side: str) -> str:
    keep = (
        ", or choose one of the two LoRAs instead of using both if they are two epochs of one "
        "training or the two files have the same content"
    )
    if side == INPUT_SIDE:
        return (
            f"Try the output side (the default: {SAME_SEED_MEASURE}), lower the amount, or remove "
            f"fewer directions with the directions option{keep}"
        )
    return f"Lower the amount, or remove fewer directions with the directions option{keep}"


_OVERLAP_ADVICE = (
    "Measure the pair again with the compat command (the reference and the fixed LoRA) to see "
    "where the overlap is now"
)


def overlap_finding(path: Path, side: str, amount: float, directions: Directions) -> Finding:
    """What the fix does to the overlap of the output directions that `compat` reports.

    Output side, full amount and every direction: the columns of the written update are orthogonal
    to every output direction of the reference (`core.compat_fix_math`), so the overlap goes to
    about 0 in the modules corrected, up to the rounding of the output precision (certain: it
    follows from the projection). Output side with less: the overlap usually goes down, but the
    math does not guarantee it (the directions the overlap counts are cut at 90% of the energy of
    the written update, which changes with the projection), so it is probable. Input side: the
    fix does not act on the output directions, so the overlap can go either way (probable)."""
    if side == INPUT_SIDE:
        return _overlap_may_move(path)
    if amount == FULL_AMOUNT and directions == ALL_DIRECTIONS:
        return warning(
            Code.FIX_OVERLAP_REMOVED,
            message(
                path,
                "the fix changes only the up matrices of this LoRA, and with the full amount and "
                "every direction the columns of the update it writes are orthogonal to the "
                "output directions of the reference, so the overlap of the output directions "
                "that the compatibility check reports goes to about 0 in the modules that were "
                "corrected (up to the rounding of the output precision). The number in this "
                "report is the one measured on the written file",
                "Measure the pair again with the compat command (the reference and the fixed "
                "LoRA) to confirm it. An overlap of 0 says the two LoRAs no longer write into "
                "the same output directions; that the images improve is to verify on Anima",
            ),
        )
    return warning(
        Code.FIX_OVERLAP_LOWER,
        message(
            path,
            "the fix changes only the up matrices of this LoRA and, with "
            f"{_limits(amount, directions)}, removes only part of what lies along the output "
            "directions of the reference, so the overlap of the output directions that the "
            "compatibility check reports usually goes down, but not to 0 and not in every case: "
            "it is measured on the left singular vectors of the written update. The number in "
            "this report is the one measured on the file",
            _OVERLAP_ADVICE,
        ),
        Reliability.PROBABLE,
    )


def _limits(amount: float, directions: Directions) -> str:
    found = []
    if amount != FULL_AMOUNT:
        found.append(f"an amount of {amount:g}")
    if directions != ALL_DIRECTIONS:
        found.append(f"only the {directions} strongest directions")
    return " and ".join(found)


def _overlap_may_move(path: Path) -> Finding:
    return warning(
        Code.FIX_OVERLAP_MAY_MOVE,
        message(
            path,
            "the fix changes only the down matrices of this LoRA and aims at the cosine, the part "
            "of the two updates that points the same way, not at the overlap of the output "
            "directions that the compatibility check reports. That overlap is measured on the "
            "left singular vectors of the written update and can go up or down, over the whole "
            "scale; the number in this report is the one measured on the file",
            _OVERLAP_ADVICE,
        ),
        Reliability.PROBABLE,
    )


def blocks_limited_finding(path: Path, blocks: Sequence[int]) -> Finding:
    """The fix was limited to some blocks: the pair as a whole cannot go to 0.

    The modules of the other blocks are copied, so what they have in common with the reference
    stays in them: the cosine and the overlap of the whole pair stay above what the corrected
    modules alone would give, and only the corrected blocks go down as the other findings say
    (certain: it follows from the construction)."""
    chosen = sorted(blocks)
    only = f"only {block_list(chosen)} {'was' if len(chosen) == 1 else 'were'}"
    return warning(
        Code.FIX_BLOCKS_LIMITED,
        message(
            path,
            f"{only} corrected and the other blocks are copied as they are, so the cosine and "
            "the overlap of the two LoRAs as a whole do not go to 0 in total: the copied blocks "
            "keep what they have in common with the reference. The numbers of the corrected "
            "blocks do go down, as the other notes say; the table per block shows both",
            "To correct the whole pair, run the fix again without the blocks option. "
            "Measure the result with the compat command",
        ),
    )


def same_initialisation_findings(
    path: Path, share: float | None, chance: float | None, remaining: float | None
) -> tuple[Finding, ...]:
    """The input side warning: most of the energy of the `down` matrices of this LoRA lies in the
    input directions of the reference, far above what unrelated LoRAs have.

    `share` and `chance` are the shares of the `down` energy of the LoRA to fix inside the input
    directions of the reference, measured and expected by chance (None: not measured); `remaining`
    is the share of the update that remains after the fix (None: not measured). It is given on the
    input side only, on purpose (the user decided so): the shares are measured only there, and on
    the output side the fix does not remove those directions, so there is nothing to act on."""
    if share is None or chance is None:
        return ()
    if share < SAME_INIT_MIN_SHARE or share < SAME_INIT_CHANCE_RATIO * chance:
        return ()
    left = (
        f"; after the fix only {remaining:.0%} of the update of this LoRA remains"
        if (remaining is not None)
        else ""
    )
    return (
        warning(
            Code.FIX_SAME_INITIALISATION,
            message(
                path,
                f"{share:.0%} of the energy of the down matrices of this LoRA lies in the input "
                f"directions of the reference, where unrelated LoRAs would have about "
                f"{chance:.0%}. The likely cause is the same starting point (for example the same "
                "seed); two epochs of one training or the same training data give the same "
                f"picture. The input side removes those directions{left}",
                f"Use the output side (the default): it removes the part of the update that "
                f"writes into the same output directions, and {SAME_SEED_MEASURE}",
            ),
            Reliability.PROBABLE,
        ),
    )


def nothing_changed_finding(path: Path, amount: float) -> Finding:
    """No module was changed: the amount is 0, or the reference gave nothing to remove."""
    if amount == NO_AMOUNT:
        problem = (
            "the amount is 0, so nothing was changed: the file written holds the same weights "
            "as this LoRA"
        )
        advice = "Use an amount above 0 (1 removes all the common part) to correct the LoRA"
    else:
        problem = (
            "no module of this LoRA was changed: the reference has no update in any module "
            "that both LoRAs share, so there is nothing to remove"
        )
        advice = "Check that the reference is the LoRA you meant"
    return warning(Code.FIX_NOTHING_CHANGED, message(path, problem, advice))


def rounding_findings(path: Path, precision: str, cosine: float | None) -> tuple[Finding, ...]:
    """A warning when the cosine after the fix, measured on the rounded numbers, is not 0."""
    if cosine is None or abs(cosine) <= ROUNDING_COSINE_TOLERANCE:
        return ()
    return (
        warning(
            Code.FIX_ROUNDING,
            message(
                path,
                f"after rounding to {precision} the cosine of the two LoRAs is {cosine:+.4f} and "
                f"not 0 (the limit is {ROUNDING_COSINE_TOLERANCE}): {precision} cannot hold the "
                "result of the fix exactly",
                "Write the fixed LoRA in fp32 to keep the cosine at 0",
            ),
        ),
    )


def copied_findings(
    path: Path, counts: FixCounts, blocks: Sequence[int] | None
) -> tuple[Finding, ...]:
    """One finding for each kind of module that was copied, when there are some."""
    found: list[Finding] = []
    if counts.copied_only_fixed:
        n = counts.copied_only_fixed
        found.append(
            _copied(
                Code.FIX_COPIED_ONLY_FIXED,
                path,
                f"{_modules(n)} of this LoRA {'is' if n == 1 else 'are'} not in the reference, "
                f"so nothing there conflicts with it; {'it was' if n == 1 else 'they were'} "
                f"{COPIED}",
            )
        )
    if counts.copied_text_encoder:
        n = counts.copied_text_encoder
        found.append(
            _copied(
                Code.FIX_COPIED_TEXT_ENCODER,
                path,
                f"{n} text encoder {'module' if n == 1 else 'modules'} of this LoRA {_were(n)} "
                f"{COPIED}: the fix works on the modules of the DiT only",
            )
        )
    if counts.copied_outside_blocks:
        n = counts.copied_outside_blocks
        chosen = f" ({block_list(sorted(blocks))})" if blocks else ""
        found.append(
            _copied(
                Code.FIX_COPIED_OUTSIDE_BLOCKS,
                path,
                f"{_modules(n)} outside the chosen blocks{chosen} {_were(n)} {COPIED}",
            )
        )
    if counts.copied_no_update:
        n = counts.copied_no_update
        found.append(
            _copied(
                Code.FIX_COPIED_NO_UPDATE,
                path,
                f"{_modules(n)} {_were(n)} {COPIED} because the reference or this LoRA "
                "has no update there (an alpha of 0, or factors that are all zero)",
            )
        )
    return tuple(found)


def _copied(code: Code, path: Path, problem: str) -> Finding:
    return warning(code, message(path, problem, "Nothing to do"))


def problem_findings(
    path: Path, problems: Sequence[ModuleProblem], damaged: Sequence[str] = ()
) -> tuple[Finding, ...]:
    """A warning for the modules that had a problem and were copied.

    `damaged` names the modules of the LoRA to fix that hold NaN or infinite numbers: they were
    copied as they are, so the written file holds those numbers too. The warning says so, that they
    come from the source LoRA and not from the fix, and what to do. Without them the problem is in
    the reference or is numbers too large to measure, and the written values are finite."""
    if not problems:
        return ()
    shown = "; ".join(f"{p.name}: {p.module}: {p.problem}" for p in problems[:_SHOWN_PROBLEMS])
    count = len({p.module for p in problems})
    text = f"{_modules(count)} could not be corrected and {_were(count)} {COPIED} ({shown})"
    advice = "The file may be damaged: download or save it again, then fix again"
    if damaged:
        text += (
            f". The written file contains NaN or infinite numbers in {_listed(damaged)}: they "
            "come from the source LoRA, which holds them, not from the fix"
        )
        advice = (
            "Check the source LoRA with the analyze command; if it is damaged, retrain it or use "
            "another epoch of the training. Do not use the written file as it is"
        )
    return (warning(Code.FIX_MODULE_PROBLEM, message(path, text, advice)),)


def _listed(modules: Sequence[str]) -> str:
    shown = ", ".join(modules[:_SHOWN_PROBLEMS])
    more = len(modules) - _SHOWN_PROBLEMS
    return f"{_modules(len(modules))} ({shown}{f' and {more} more' if more > 0 else ''})"


def text_findings(code: Code, texts: Sequence[str]) -> tuple[Finding, ...]:
    """The plain texts of the metadata and of the precision, as findings of `code`."""
    return tuple(warning(code, text) for text in texts)
