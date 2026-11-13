"""The recipe of a conflict fix, made from the request and the recognized LoRAs (no torch).

File names only, never paths (escaped when the real name cannot be stored); the hashes come
later (`LoraFixRecipe.with_hashes`). Both LoRAs are recorded as the other LoRA recipes record
one: strength 1, neutral block weights, the generation they were made for and the one they are
read against, which are the same here.
"""

from typing import Any

from anima_merger import __version__
from anima_merger.core.compat_fix_request import CompatFixRequest
from anima_merger.core.compat_fix_thresholds import PAIR_STRENGTH
from anima_merger.core.lora_merge_prepare import PreparedMerge, PreparedMergeLora
from anima_merger.core.merge_recipe import recorded_name
from anima_merger.core.recipe_lora_fix import (
    LORA_FIX_SCHEMA_VERSION,
    LoraFixRecipe,
    build_lora_fix_recipe,
)
from anima_merger.core.weights import BlockWeights


def _lora(item: PreparedMergeLora, prepared: PreparedMerge) -> dict[str, Any]:
    return {
        "file_name": recorded_name(item.entry.header.path.name),
        "sha256": None,
        "strength": PAIR_STRENGTH,
        "weights": BlockWeights(prepared.profile).to_dict(),
        "source_blocks": item.made_for,
        "mapped_blocks": prepared.target_blocks,
        "source_assumed": item.origin.assumed,
    }


def fix_recipe(request: CompatFixRequest, prepared: PreparedMerge) -> LoraFixRecipe:
    """The recipe with no hashes yet. Raises InvalidRecipe when it is not valid; it is built
    before any hashing so a problem costs no time."""
    reference, fixed = prepared.loras
    return build_lora_fix_recipe(
        schema_version=LORA_FIX_SCHEMA_VERSION,
        operation="lora_fix",
        app_version=__version__,
        reference=_lora(reference, prepared),
        fix=_lora(fixed, prepared),
        target_blocks=prepared.target_blocks,
        method="projection",
        amount=float(request.amount),
        directions=request.directions,
        side=request.side,
        blocks=None if request.blocks is None else sorted(request.blocks),
        metadata=request.metadata.value,
        precision="keep" if request.precision is None else request.precision.value,
    )
