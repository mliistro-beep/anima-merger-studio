"""Checks of what an operation plans to write: the keys it must keep, and merge weights."""

from collections.abc import Collection

from anima_merger.core.arch import AnimaModel, ArchProfile
from anima_merger.core.messages import count_phrase, message
from anima_merger.core.safety_types import (
    Code,
    Reliability,
    SafetyReport,
    error,
    warning,
)
from anima_merger.core.weights import BlockWeights, block_groups

_SHOWN_GROUPS = 4


def _group_of(profile: ArchProfile, model: AnimaModel, key: str) -> str:
    spec = profile.tensors.get(key)
    if spec is not None:
        return spec.group
    return next(info.group for info in model.keys.values() if info.canonical == key)


def check_output_complete(
    output_profile: ArchProfile, model_a: AnimaModel, planned_keys: Collection[str]
) -> SafetyReport:
    """An error unless the planned output holds every tensor it must have.

    `output_profile` is the profile the output will have (the generation of the largest
    model, A) and `planned_keys` are canonical keys (without the file prefix) of the tensors
    the output will hold. Required: every tensor of `output_profile` (blended or copied), plus
    the opaque groups of `model_a` (the Semantic Connector of A is kept as it is). The opaque
    groups of a model that is not A are not required: dropping them is the approved warning of
    `check_checkpoints`, not an error here.
    """
    planned = set(planned_keys)
    required = [*output_profile.tensors]
    required += [info.canonical for info in model_a.keys.values() if info.kind == "opaque"]
    mains = block_groups(output_profile)
    groups = {
        key: _group_of(output_profile, model_a, key) for key in required if key not in planned
    }
    if not groups:
        return SafetyReport()
    # Extras (llm_adapter, pos_embedder, a connector...) come first: they are what a careless
    # plan drops, and a list of 28 blocks must not hide them.
    missing = sorted(groups, key=lambda key: (groups[key] in mains, key))
    names = sorted(set(groups.values()), key=lambda g: (g in mains, g))
    shown = ", ".join(names[:_SHOWN_GROUPS])
    more = f" and {len(names) - _SHOWN_GROUPS} more" if len(names) > _SHOWN_GROUPS else ""
    return SafetyReport(
        (
            error(
                Code.OUTPUT_DROPS_KEYS,
                message(
                    model_a.path,
                    f"the planned output is not complete: it lacks tensors of {shown}{more}: "
                    + count_phrase("missing key", "missing keys", missing),
                    "Add every tensor of the output model (copied from model A where it is not "
                    "blended): without them the file may not load or may not be recognized "
                    "as Anima",
                ),
            ),
        )
    )


def check_merge_weights(
    weights: BlockWeights, *, low: float = 0.0, high: float = 1.0
) -> SafetyReport:
    """A warning when an effective weight is outside [low, high] (not an error).

    It looks at the effective values (`BlockWeights.effective_values`): the weight each group
    really gets, the product with each component factor, and single tensors. A global weight
    that every entry overrides is not reported. Values that are not finite, beyond the limit
    of BlockWeights, or whose product goes beyond it, are refused earlier, when the weights are
    made. For a LoRA, where negative values make sense, pass `low=-MAX_WEIGHT`.
    """
    outside = [label for label, value in weights.effective_values() if not low <= value <= high]
    if not outside:
        return SafetyReport()
    phrase = count_phrase("value", "values", outside)
    verb = "is" if len(outside) == 1 else "are"
    return SafetyReport(
        (
            warning(
                Code.WEIGHTS_OUT_OF_RANGE,
                f"{phrase} {verb} outside the usual range {low:g} to {high:g}, which can give "
                "distorted or unexpected results. Use values from "
                f"{low:g} to {high:g} unless you want that on purpose",
                Reliability.PROBABLE,
            ),
        )
    )
