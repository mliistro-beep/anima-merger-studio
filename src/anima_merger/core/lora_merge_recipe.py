"""The recipe of a LoRA merge, made from the request and the plan (hashes and energy come later)."""

from typing import Literal

from anima_merger import __version__
from anima_merger.core.lora_merge_plan import MergePlan
from anima_merger.core.lora_merge_request import LoraMergeRequest
from anima_merger.core.merge_recipe import recorded_name
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe, build_lora_merge_recipe

Operation = Literal["lora_merge", "lora_resize"]


def merge_recipe(
    request: LoraMergeRequest, plan: MergePlan, operation: Operation = "lora_merge"
) -> LoraMergeRecipe:
    """The recipe with no hashes and no energy yet (`LoraMergeRecipe.with_hashes` and
    `with_energy` add them): file names only, never paths, escaped when the real name cannot be
    stored. Raises InvalidRecipe when it is not valid; it is built before any hashing so a problem
    costs no time."""
    target = plan.prepared.target_blocks
    rule = request.rule
    loras = [
        {
            "file_name": recorded_name(item.entry.header.path.name),
            "sha256": None,
            "strength": float(item.entry.strength),
            "weights": item.source.weights.to_dict(),
            "source_blocks": item.made_for,
            "mapped_blocks": target,
            "source_assumed": item.origin.assumed,
        }
        for item in plan.prepared.loras
    ]
    return build_lora_merge_recipe(
        schema_version=3,
        operation=operation,
        app_version=__version__,
        loras=loras,
        target_blocks=target,
        mode=request.mode.value,
        rank=None if rule is None else rule.max_rank,
        rank_method=rule.method.value if rule is not None and rule.is_dynamic else None,
        rank_param=rule.param if rule is not None and rule.is_dynamic else None,
        energy_kept=None,
        include_text_encoder=request.include_text_encoder,
        metadata=request.metadata.value,
        file_format=request.file_format,
        precision="keep" if request.precision is None else request.precision.value,
    )
