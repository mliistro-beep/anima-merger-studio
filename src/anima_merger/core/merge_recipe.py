"""The recipe of a merge, made from the request and the plan, and the findings about its names."""

from pathlib import Path

from anima_merger import __version__
from anima_merger.core.escape import escape_for_record
from anima_merger.core.io import short_text
from anima_merger.core.merge_plan import MergePlan
from anima_merger.core.merge_request import MergeRequest
from anima_merger.core.messages import message
from anima_merger.core.recipe import MAX_FILE_NAME_CHARS, Recipe, build_recipe
from anima_merger.core.safety_types import Code, Finding, warning


def recorded_name(real: str) -> str:
    """The name of a source as the recipe records it (`core.escape.escape_for_record`)."""
    return escape_for_record(real, limit=MAX_FILE_NAME_CHARS)


def merge_recipe(request: MergeRequest, plan: MergePlan) -> Recipe:
    """The recipe, with no hashes yet (`Recipe.with_hashes` adds them): file names only, never
    paths, escaped when the real name cannot be stored. Raises InvalidRecipe when it is not valid;
    it is built before any hashing so a problem costs no time."""
    sources = [
        {
            "role": chr(ord("A") + index),
            "file_name": recorded_name(loaded.header.path.name),
            "sha256": None,
            "block_count": loaded.model.block_count,
            "prefix": loaded.model.prefix,
        }
        for index, loaded in enumerate(plan.models)
    ]
    precision = "keep" if request.precision is None else request.precision.value
    return build_recipe(
        schema_version=1,
        app_version=__version__,
        method=request.method,
        sources=sources,
        weights=request.weights.to_dict(),
        precision=precision,
        output_prefix=plan.prefix,
        new_blocks=request.new_blocks,
        seed=request.seed,
    )


def name_finding(path: Path) -> Finding | None:
    """A warning when the name of this file is recorded in the recipe in another form."""
    real = path.name
    recorded = recorded_name(real)
    if recorded == real:
        return None
    return warning(
        Code.RECORDED_NAME_DIFFERS,
        message(
            path,
            f"the name of this source is recorded in the recipe as "
            f"{short_text(recorded)}, because the real name has characters that "
            "cannot be stored there (control or invisible characters, bytes that "
            "are not UTF-8, a backslash) or is too long",
            "Nothing is wrong with the file; rename it if you want the recipe to "
            "show its real name",
        ),
    )


def name_findings(plan: MergePlan) -> tuple[Finding, ...]:
    """A warning for each source whose recorded name differs from its real one."""
    found = (name_finding(loaded.header.path) for loaded in plan.models)
    return tuple(finding for finding in found if finding is not None)
