"""A merge whose weights give back one of its models unchanged.

A weight of 0 on every tensor gives A with every method (the automatic ones follow
A + w * (result - A)). A weight of 1 everywhere gives B with weighted_sum and slerp only: with
add_difference it is A plus the whole difference, with cosine and Model Stock the full automatic
result. Nothing is wrong with the files, but the output is a copy of a model the user already
has: a warning says so before any file is written, with what to change. Blocks that only A has
(new blocks kept from A) make the result not quite B, so the B warning is not given then.
"""

from anima_merger.core.merge_plan import MergePlan
from anima_merger.core.safety_types import Code, Finding, warning

_GIVES_B = frozenset({"weighted_sum", "slerp"})

_A_MESSAGE = (
    "Every weight is 0, so the result is model A unchanged: the merge would only write a copy of "
    "A. Give the weights how much to take from the other model, for example 0.5."
)
_B_MESSAGE = (
    "Every weight is 1, so the result is model B unchanged: the merge would only write a copy of "
    "B. With the flat preset, the Upper value (empty means 1) is how much to take from B: write "
    "for example 0.5."
)


def unchanged_findings(plan: MergePlan, method: str) -> tuple[Finding, ...]:
    """A warning when every merged tensor takes weight 0 (A unchanged) or 1 (B unchanged)."""
    weights = {step.weight for step in plan.steps if step.action in ("blend", "weight_zero")}
    if weights == {0.0}:
        return (warning(Code.MERGE_GIVES_A, _A_MESSAGE),)
    kept_from_a = any(step.action == "unmatched" for step in plan.steps)
    if weights == {1.0} and method in _GIVES_B and not kept_from_a:
        return (warning(Code.MERGE_GIVES_B, _B_MESSAGE),)
    return ()
