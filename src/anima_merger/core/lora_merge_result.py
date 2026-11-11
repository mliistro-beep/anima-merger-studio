"""What a LoRA merge returns: the file, the warnings, the recipe, the counts and the energy."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.core.lora_merge_plan import MergePlan
from anima_merger.core.lora_merge_tensors import ModuleEnergy
from anima_merger.core.messages import count_phrase
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.core.safety_types import SafetyReport

# A module that keeps less of the energy of its update than this gets a warning. 90% is a
# judgement, not a measured limit: how much loss shows in the images is to verify on Anima.
ENERGY_WARNING_THRESHOLD: Final = 0.9


@dataclass(frozen=True)
class MergeStats:
    """What the output holds, in counts of modules (not of values).

    `skipped_weight_zero` counts the LoRA modules that contribute nothing because their weight
    or their alpha is 0 (their factors were never read), `skipped_copy_weights` those the block
    weights say to copy, `text_encoder_left_out` the text encoder modules the option leaves out.
    `truncated` is the number of modules whose rank is below what their update needs (svd).
    """

    modules: int
    text_encoder_modules: int
    skipped_weight_zero: int
    skipped_copy_weights: int
    text_encoder_left_out: int
    min_rank: int
    max_rank: int
    truncated: int


def merge_stats(plan: MergePlan) -> MergeStats:
    ranks = [module.rank for module in plan.modules]
    return MergeStats(
        len(plan.modules),
        plan.text_encoder_modules,
        plan.skipped_weight_zero,
        plan.skipped_copy_weights,
        plan.text_encoder_left_out,
        min(ranks),
        max(ranks),
        sum(module.truncated for module in plan.modules),
    )


@dataclass(frozen=True)
class MergeEnergy:
    """The energy the svd mode kept: overall (weighted by the energy of each module) and per module.

    The energy of a module is the squared Frobenius norm of the sum of the updates; `share` is
    the part of it the rank holds. `low` lists the modules below `ENERGY_WARNING_THRESHOLD`.
    """

    share: float
    modules: tuple[ModuleEnergy, ...]
    low: tuple[ModuleEnergy, ...]


def summarize_energy(energies: Sequence[ModuleEnergy]) -> MergeEnergy:
    kept = sum(item.kept for item in energies)
    total = sum(item.total for item in energies)
    low = tuple(sorted((e for e in energies if e.share < ENERGY_WARNING_THRESHOLD), key=_share))
    return MergeEnergy(kept / total if total > 0.0 else 1.0, tuple(energies), low)


def _share(item: ModuleEnergy) -> float:
    return item.share


def energy_warnings(energy: MergeEnergy, rank: int) -> tuple[str, ...]:
    """The warning for the modules that keep less than the threshold, in plain words."""
    if not energy.low:
        return ()
    names = [item.module for item in energy.low]
    weakest = energy.low[0]
    text = (
        f"At rank {rank}, {count_phrase('module keeps', 'modules keep', names)} less than "
        f"{ENERGY_WARNING_THRESHOLD:.0%} of the energy of the merged update (the weakest, "
        f"{weakest.module}, keeps {weakest.share:.1%}; overall {energy.share:.1%}). The energy is "
        "the share of the squared size of the sum of the updates that the rank holds, measured on "
        "the float32 factors before the rounding to the output type, which comes on top of it "
        "(for bf16 or fp16); the rest is lost for good in this file (certain, it is measured "
        "on the weights). How much that changes the images is to verify on Anima. Use a higher "
        "rank, or the concat mode, which loses nothing"
    )
    return (text,)


@dataclass(frozen=True)
class LoraMergeResult:
    """The file written, what the user has to be told, the recipe stored in it and the counts.

    `energy` is None in the concat mode (nothing is lost). `text_encoder_unverified` is the
    number of text encoder modules written: no loader was verified to apply them for Anima.
    """

    path: Path
    warnings: tuple[str, ...]
    recipe: LoraMergeRecipe
    stats: MergeStats
    energy: MergeEnergy | None
    text_encoder_unverified: int


@dataclass(frozen=True)
class MergeCheck:
    """What `check_lora_merge` found without writing: the report and the size of the output.

    `estimated_bytes` is the size of the file: tensor data, header and metadata (measured with the
    hashes and energy a real run adds to the recipe).
    """

    report: SafetyReport
    stats: MergeStats
    target_blocks: int
    estimated_bytes: int
    recipe: LoraMergeRecipe
