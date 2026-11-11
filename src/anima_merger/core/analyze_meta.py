"""Split the metadata of a file in this app's recipe, training keys and everything else.

The recipe is read with `core.recipe` (validated, never trusted). `ss_*` keys are what sd-scripts
and similar tools write about a training run. Everything else, including the keys other merge
programs write (NeoMerger's merge_type, block_weights...), is shown as the file states it: no
parsing and no import, because this app cannot know what those programs meant. Keys and values
are escaped and shortened, lists are cut at `MAX_META_ITEMS` with the exact totals, and the order
is the sorted key order so the same file always gives the same report.
"""

from collections.abc import Mapping

from anima_merger.core.analyze_types import (
    MAX_META_ITEMS,
    MAX_META_KEY_CHARS,
    MAX_META_VALUE_CHARS,
    MetadataSplit,
    MetaItem,
)
from anima_merger.core.escape import escape_for_record
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.recipe import RECIPE_KEY, RecipeError, parse_any_recipe
from anima_merger.core.recipe_lora_merge import AnyRecipe

TRAINING_PREFIX = "ss_"
_PROBLEM_CHARS = 300


def _items(metadata: Mapping[str, str], keys: list[str]) -> tuple[MetaItem, ...]:
    return tuple(
        MetaItem(
            escape_for_record(key, limit=MAX_META_KEY_CHARS),
            escape_for_record(metadata[key], limit=MAX_META_VALUE_CHARS),
        )
        for key in keys[:MAX_META_ITEMS]
    )


def _recipe(text: str | None) -> tuple[AnyRecipe | None, str | None]:
    if text is None:
        return None, None
    try:
        return parse_any_recipe(text), None
    except RecipeError as exc:
        return None, escape_for_record(str(exc), limit=_PROBLEM_CHARS)


def split_metadata(header: SafetensorsHeader) -> MetadataSplit:
    """The metadata of a header in its three parts."""
    metadata = header.metadata
    recipe, problem = _recipe(metadata.get(RECIPE_KEY))
    keys = sorted(key for key in metadata if key != RECIPE_KEY)
    training = [key for key in keys if key.startswith(TRAINING_PREFIX)]
    others = [key for key in keys if not key.startswith(TRAINING_PREFIX)]
    return MetadataSplit(
        recipe=recipe,
        recipe_problem=problem,
        training=_items(metadata, training),
        training_total=len(training),
        others=_items(metadata, others),
        others_total=len(others),
    )
