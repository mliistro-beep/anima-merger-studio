"""effective_weight: how strongly a LoRA changes one checkpoint tensor."""

import math

from anima_merger.core.arch import LoraTarget
from anima_merger.core.lora_delta_errors import InvalidDeltaValue, LoraTargetMismatch
from anima_merger.core.weights import BlockWeights


def effective_weight(strength: float, weights: BlockWeights, target: LoraTarget) -> float | None:
    """The user's LoRA strength times the block weight of the tensor the module changes.

    The block weight is `BlockWeights.weight_for` of the target's checkpoint key: tensor
    override, else block / range / global weight times the component factor. Targets outside the
    main blocks (llm_adapter...) follow the weight of their group. Returns None when the weights
    say the tensor is copied and never blended: the module then makes no update. The strength
    may be negative. A text encoder module has no block weight and is refused; the caller leaves
    those out.
    """
    if not math.isfinite(strength):
        raise InvalidDeltaValue(
            f"the LoRA strength must be a finite number, not {strength}. "
            "Use a number such as 1.0, or a negative one to subtract the LoRA"
        )
    if target.part != "dit":
        raise LoraTargetMismatch(
            "a text encoder module has no block weights and is not baked into the checkpoint "
            "weights. Leave the text encoder modules out of the DiT update"
        )
    weight = weights.weight_for(target.weight_key)
    if weight is None:
        return None
    result = strength * weight
    if not math.isfinite(result):
        raise InvalidDeltaValue(
            f"the strength {strength} times the block weight {weight} is not a finite number. "
            "Use a smaller strength or smaller block weights"
        )
    return result
