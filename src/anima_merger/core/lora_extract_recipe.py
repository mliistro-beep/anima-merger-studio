"""The recipe and the metadata of a LoRA extraction, made from the request and the plan."""

from collections.abc import Mapping

from anima_merger import __version__
from anima_merger.core.lora_extract_factors import OVERSAMPLE, POWER_ITERATIONS, SEED
from anima_merger.core.lora_extract_plan import ExtractPlan, ModulePlan
from anima_merger.core.lora_extract_request import ExtractGroup, LoraExtractRequest
from anima_merger.core.lora_merge_metadata import ALPHA_KEY, DIM_KEY
from anima_merger.core.merge_recipe import recorded_name
from anima_merger.core.recipe import RECIPE_KEY
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe, build_lora_extract_recipe


def extract_recipe(request: LoraExtractRequest, plan: ExtractPlan) -> LoraExtractRecipe:
    """The recipe with no hashes and no energy yet (`LoraExtractRecipe.with_hashes` and
    `with_energy` add them): file names only, never paths, escaped when the real name cannot be
    stored. Raises InvalidRecipe when it is not valid; it is built before any hashing so a
    problem costs no time."""
    rule = request.rule
    sides = {
        role: {
            "file_name": recorded_name(loaded.header.path.name),
            "sha256": None,
            "block_count": loaded.model.block_count,
            "prefix": loaded.model.prefix,
        }
        for role, loaded in (("base", plan.prepared.base), ("tuned", plan.prepared.tuned))
    }
    return build_lora_extract_recipe(
        schema_version=4,
        operation="lora_extract",
        app_version=__version__,
        groups=[group.value for group in ExtractGroup if group in request.include],
        rank=rule.max_rank,
        rank_method=rule.method.value if rule.is_dynamic else None,
        rank_param=rule.param if rule.is_dynamic else None,
        energy_kept=None,
        svd={
            "method": plan.svd_method,
            "oversample": OVERSAMPLE,
            "power_iterations": POWER_ITERATIONS,
            "seed": SEED,
        },
        file_format=request.file_format,
        precision="keep" if request.precision is None else request.precision.value,
        **sides,
    )


def extract_metadata(recipe_json: str, modules: tuple[ModulePlan, ...]) -> Mapping[str, str]:
    """The metadata of the output: the recipe, and the rank (`ss_network_dim`, and the alpha, which
    is the same number) only when every module has the same one; a missing key never lies."""
    metadata = {RECIPE_KEY: recipe_json}
    ranks = {module.rank for module in modules}
    if len(ranks) == 1:
        (rank,) = ranks
        metadata[DIM_KEY] = str(rank)
        metadata[ALPHA_KEY] = str(rank)
    return metadata
