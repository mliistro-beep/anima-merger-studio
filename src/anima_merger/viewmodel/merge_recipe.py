"""Loading the recipe of a merged file into the Merge form (no Qt).

`load_recipe` reads only the header of the file (the core function behind `anima-merger
recipe`), checks that the recipe is the one of a checkpoint merge and looks for the source files
by name (a recipe holds file names, never folders), first in the folders it is given (those of
the models the user already chose) and then beside the recipe's file. A link is never taken as a
source. A source found by name is not proved to be the same file: the hash in the recipe is not
checked here, because that would read the whole file; the page does it in the background and
`hash_warning` says what a difference means. `apply_recipe` puts the result in a form. Every
failure is a `RecipeLoadError` whose message says what to do.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from anima_merger.cli_recipe_format import no_recipe_line, recipe_lines
from anima_merger.core.arch import GENERATIONS, PREFIXES, build_profile
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import read_header, short_text
from anima_merger.core.recipe import Recipe, RecipeError, read_any_recipe
from anima_merger.core.recipe_lora_merge import AnyRecipe
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_text import format_weights
from anima_merger.viewmodel.merge_form import MODEL_SLOTS, MergeForm, WeightsSource
from anima_merger.viewmodel.model_summary import ModelPathError, check_model_path

DEFAULT_OUTPUT_PREFIX: Final = PREFIXES[0]  # what a merge writes unless it keeps the one of A


class RecipeLoadError(AnimaMergerError):
    """The recipe of a file cannot be loaded; the message says what to do."""


@dataclass(frozen=True)
class SourceRef:
    role: str
    file_name: str
    path: Path | None  # where the file was found, or None
    sha256: str | None = None  # the hash the recipe holds, or None
    block_count: int | None = None  # the block count the recipe read in the source


@dataclass(frozen=True)
class LoadedRecipe:
    file: Path
    method: str
    sources: tuple[SourceRef, ...]
    weights_text: str
    block_count: int  # of model A: the layout the weights are written for
    precision: str
    keep_prefix: bool
    new_blocks: str
    seed: int | None
    no_hash: bool


def _problem(text: str) -> RecipeLoadError:
    return RecipeLoadError(text)


def read_recipe_file(path_text: str) -> tuple[Path, AnyRecipe | None]:
    """The path and the recipe of a model file (None when it has none)."""
    try:
        path = check_model_path(path_text)
    except ModelPathError as problem:
        raise _problem(str(problem)) from problem
    try:
        return path, read_any_recipe(read_header(path))
    except RecipeError as problem:
        raise _problem(
            f"The recipe in {short_text(path.name)} is damaged or cannot be read: {problem}."
        ) from problem
    except AnimaMergerError as problem:
        raise _problem(
            f"The file {short_text(path.name)} could not be read as a safetensors file "
            f"({problem}). Check that it is complete, or choose another file."
        ) from problem
    except OSError as problem:
        raise _problem(
            f"The file {short_text(path.name)} could not be read ({problem.strerror or problem}). "
            "Check that it is still there and that you may open it."
        ) from problem


def find_source(file_name: str, folders: Sequence[Path]) -> Path | None:
    """The first regular file of that name in the folders; a link, or a folder that cannot be
    looked into, is skipped."""
    for folder in folders:
        candidate = folder / file_name
        try:
            if candidate.is_file() and not candidate.is_symlink():
                return candidate
        except OSError:
            continue
    return None


def load_recipe(path_text: str, search_dirs: Sequence[Path] = ()) -> LoadedRecipe:
    """The recipe of the merged model at `path_text`, with its sources looked for in
    `search_dirs` first and then beside it."""
    path, recipe = read_recipe_file(path_text)
    if recipe is None:
        raise _problem(
            f"{short_text(path.name)} has no recipe. Only files made by Anima Merger Studio carry "
            "one: this file was made by another tool, or the recipe was removed. Choose a file "
            "made by this app, or fill the form by hand."
        )
    if not isinstance(recipe, Recipe):
        raise _problem(
            f"The recipe of {short_text(path.name)} is not a checkpoint merge (it is a bake, a "
            "LoRA merge, a LoRA extraction or a conflict fix), so the Merge page cannot load "
            "it. Open the page that made the file."
        )
    folders = (*search_dirs, path.parent)
    block_count = recipe.sources[0].block_count
    try:
        weights = recipe.block_weights(build_profile(GENERATIONS[block_count]))
    except WeightsError as problem:
        raise _problem(
            f"The weights stored in {short_text(path.name)} do not fit the layout of model A "
            f"({problem}). The model itself is not affected; write the weights by hand."
        ) from problem
    return LoadedRecipe(
        file=path,
        method=recipe.method,
        sources=tuple(
            SourceRef(
                s.role, s.file_name, find_source(s.file_name, folders), s.sha256, s.block_count
            )
            for s in recipe.sources
        ),
        weights_text=format_weights(weights),
        block_count=block_count,
        precision=recipe.precision,
        keep_prefix=recipe.output_prefix != DEFAULT_OUTPUT_PREFIX,
        new_blocks=recipe.new_blocks,
        seed=recipe.seed,
        no_hash=all(source.sha256 is None for source in recipe.sources),
    )


def apply_recipe(form: MergeForm, loaded: LoadedRecipe) -> MergeForm:
    """`form` with the settings of the recipe. The output file is left as it was; a source that
    was not found leaves its field empty, so that no stale file stays there by mistake."""
    slots = [source.path for source in loaded.sources[:MODEL_SLOTS]]
    texts = [str(path) if path is not None else "" for path in slots]
    texts += [""] * (MODEL_SLOTS - len(texts))
    return replace(
        form,
        model_a=texts[0],
        model_b=texts[1],
        model_c=texts[2],
        method=loaded.method,
        source=WeightsSource.MANUAL,
        weights_text=loaded.weights_text,
        preset="",
        low="",
        high="",
        seed="" if loaded.seed is None else str(loaded.seed),
        precision=loaded.precision,
        keep_prefix=loaded.keep_prefix,
        new_blocks=loaded.new_blocks,
        no_hash=loaded.no_hash,
    )


def recipe_message(loaded: LoadedRecipe, extra: Sequence[str] = ()) -> str:
    """What was loaded and what the user has to look at, in plain words; `extra` are the lines
    the page adds later (a hash that differs, another block count)."""
    lines = [
        f"Loaded the recipe of {short_text(loaded.file.name)}: method {loaded.method}, "
        f"{len(loaded.sources)} models. The weights are loaded exactly as text."
    ]
    shown = loaded.sources[:MODEL_SLOTS]
    missing = [s.file_name for s in shown if s.path is None]
    if missing:
        names = ", ".join(short_text(name) for name in missing)
        lines.append(
            f"Not found: {names}. Choose those files by hand; the recipe stores only file names."
        )
    found = [s for s in shown if s.path is not None]
    if found and any(s.sha256 is not None for s in found):
        lines.append(
            "The models were found by name only: their hashes are being compared with the "
            "recipe in the background, and a file that differs is told here and next to its field."
        )
    elif found:
        lines.append(
            "The models were found by name only, and the recipe holds no hashes, so nothing "
            "proves that they are the same files."
        )
    if len(loaded.sources) > MODEL_SLOTS:
        lines.append(
            f"The recipe has {len(loaded.sources)} models but this page holds {MODEL_SLOTS}: "
            "only the first three were filled, so this is not the same merge."
        )
    if loaded.seed is not None:
        lines.append(
            f"The recipe has random seed {loaded.seed}. It is shown in the seed field but it is "
            "not used unless you choose random weights; the recipe does not store the lower and "
            "upper values (bounds), so random weights from this seed may not be the same. The "
            "weights the merge used are loaded as text."
        )
    return " ".join([*lines, *extra])


def hash_warning(ref: SourceRef, actual: str) -> str | None:
    """The warning for a source whose hash is not the one of the recipe, or None when it is the
    same (or the recipe holds no hash)."""
    if ref.sha256 is None or actual.lower() == ref.sha256.lower():
        return None
    return (
        f"{short_text(ref.file_name)} has the same name as the source of the recipe but a "
        "different hash: same name, different file. The merge would not be the same. Look for "
        "the right file, or go on if you know that this one is fine."
    )


def hash_failed_text(ref: SourceRef, problem: BaseException) -> str:
    """What to say when the hash of a found source could not be computed."""
    detail = (problem.strerror if isinstance(problem, OSError) else None) or str(problem)
    reason = f" ({detail})" if detail else ""
    return (
        f"The hash of {short_text(ref.file_name)} could not be computed{reason}, so it is not "
        "proved to be the same file as the one of the recipe. Check that the file is readable."
    )


def block_count_warning(ref: SourceRef, actual: int) -> str | None:
    """The warning for a source found with another block count than the recipe read, or None."""
    if ref.block_count is None or ref.block_count == actual:
        return None
    return (
        f"{short_text(ref.file_name)} has {actual} blocks but the recipe read {ref.block_count} "
        "in it: it is not the same file. The weights are shown for the file you have, so they "
        "may not mean the same as in the recipe. Check them before you go on."
    )


def recipe_report(path_text: str) -> str:
    """The text of `anima-merger recipe FILE` for a model file (the whole recipe, any kind)."""
    path, recipe = read_recipe_file(path_text)
    if recipe is None:
        return no_recipe_line(path)
    return "\n".join(recipe_lines(recipe, path))


__all__ = [
    "DEFAULT_OUTPUT_PREFIX",
    "block_count_warning",
    "find_source",
    "hash_failed_text",
    "hash_warning",
    "LoadedRecipe",
    "RecipeLoadError",
    "SourceRef",
    "apply_recipe",
    "load_recipe",
    "read_recipe_file",
    "recipe_message",
    "recipe_report",
]
