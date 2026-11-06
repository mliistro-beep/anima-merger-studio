"""The recipe of a bake, made from the request and the plan (hashes are filled in afterwards)."""

from anima_merger import __version__
from anima_merger.core.lora_apply_plan import BakePlan
from anima_merger.core.lora_apply_request import BakeRequest
from anima_merger.core.merge_recipe import recorded_name
from anima_merger.core.recipe_bake import BakeRecipe, build_bake_recipe


def bake_recipe(request: BakeRequest, plan: BakePlan) -> BakeRecipe:
    """The recipe with no hashes yet (`BakeRecipe.with_hashes` adds them): file names only,
    never paths, escaped when the real name cannot be stored. Raises InvalidRecipe when it is not
    valid; it is built before any hashing so a problem costs no time."""
    model = plan.prepared.checkpoint.model
    loras = [
        {
            "file_name": recorded_name(item.entry.header.path.name),
            "sha256": None,
            "strength": float(item.entry.strength),
            "weights": item.entry.weights.to_dict(),
            "source_blocks": item.made_for,
            "mapped_blocks": model.block_count,
            "source_assumed": item.origin.assumed,
        }
        for item in plan.prepared.loras
    ]
    checkpoint = {
        "file_name": recorded_name(plan.prepared.checkpoint.header.path.name),
        "sha256": None,
        "block_count": model.block_count,
        "prefix": model.prefix,
    }
    return build_bake_recipe(
        schema_version=2,
        operation="bake",
        app_version=__version__,
        checkpoint=checkpoint,
        loras=loras,
        precision="keep" if request.precision is None else request.precision.value,
        output_prefix=plan.prefix,
    )
