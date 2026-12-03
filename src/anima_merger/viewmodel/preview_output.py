"""The image file Start gives `generate --out`, and the folder a grid gets (no Qt).

The page names the file itself, so that it knows where the image is without reading it back from
the `Image written:` line: that line is made safe to show (`safe_text`, then `clean_line` of the
events), so a path with control or invisible characters would not match the real file. The name
is the one `generate` would choose (`cli_generate_output.resolve_output`: the folder of the images
of the settings, else the default one, then model, seed and time, `-2`, `-3`, ... when it
is taken). That folder is made here, as the script would make it, because the command takes a
given `--out` only in an existing folder. The file of the form, when there is one, is used as it
is; the command checks it again. A grid gets a new folder named as `grid` names it
(`resolve_grid_folder`: `grid_MODEL_DATE-TIME`, `-2`, ... when taken); only the folder of the images
that holds it is made here, the grid folder itself is made by the command.
"""

import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from anima_merger.cli_generate_context import Context, load_context
from anima_merger.cli_generate_output import (
    ImagesFolderNotMakeable,
    resolve_grid_folder,
    resolve_output,
)
from anima_merger.cli_grid_plan import GRID_PREFIX
from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import N_, t
from anima_merger.viewmodel.preview_form import (
    DEFAULTS,
    InvalidPreviewForm,
    PreviewForm,
    model_stem,
    parse_seed,
    preview_target,
)

_FIELD = "out"
_FOLDER_MODE = 0o755
_IMAGE_FOLDER_PROBLEM = N_(
    "The folder for the images could not be made: {folder} ({reason}). Choose another folder for "
    "the images in the settings, or an Image file in Advanced"
)
_GRID_FOLDER_PROBLEM = N_(
    "The folder for the images, which holds the grids, could not be made: {folder} ({reason}). "
    "Choose another folder for the images in the settings"
)


def start_image(
    form: PreviewForm,
    *,
    load: Callable[[], Context] = load_context,
    clock: Callable[[], datetime] = datetime.now,
) -> Path:
    """The absolute image file for Start; InvalidPreviewForm when none can be chosen."""
    given = preview_target(form)
    if given is not None:
        return given
    seed = parse_seed(form.seed, "seed")
    stem = model_stem(form)
    try:
        context = load()
        path = resolve_output(
            None,
            context.settings,
            context.paths,
            stem,
            DEFAULTS.seed if seed is None else seed,
            clock,
        )
    except AnimaMergerError as problem:
        raise _form_problem(problem) from problem
    _make_folder(path.parent)
    return Path(os.path.abspath(path))


def grid_folder(
    form: PreviewForm,
    *,
    load: Callable[[], Context] = load_context,
    clock: Callable[[], datetime] = datetime.now,
    prefix: str = GRID_PREFIX,
    stem: str | None = None,
) -> Path:
    """The absolute folder of a new grid (`prefix`: `blocks` or `explore` for those runs, which
    are grids too; `stem`: the model part of the name, else the checkpoint's);
    InvalidPreviewForm when none can be chosen."""
    stem = model_stem(form) if stem is None else stem
    try:
        context = load()
        folder = resolve_grid_folder(None, context.settings, context.paths, stem, clock, prefix)
    except AnimaMergerError as problem:
        raise _form_problem(problem, holds_grids=True) from problem
    _make_folder(folder.parent, holds_grids=True)
    return Path(os.path.abspath(folder))


def _make_folder(folder: Path, *, holds_grids: bool = False) -> None:
    try:
        folder.mkdir(mode=_FOLDER_MODE, parents=True, exist_ok=True)
    except OSError as problem:
        reason = problem.strerror or type(problem).__name__
        raise _not_made(folder, reason, holds_grids=holds_grids) from problem


def _form_problem(problem: AnimaMergerError, *, holds_grids: bool = False) -> InvalidPreviewForm:
    if isinstance(problem, ImagesFolderNotMakeable):
        return _not_made(problem.folder, problem.reason, holds_grids=holds_grids)
    return InvalidPreviewForm(str(problem), _FIELD)


def _not_made(folder: Path, reason: str, *, holds_grids: bool) -> InvalidPreviewForm:
    if holds_grids:
        return InvalidPreviewForm(t(_GRID_FOLDER_PROBLEM, folder=folder, reason=reason), _FIELD)
    return InvalidPreviewForm(t(_IMAGE_FOLDER_PROBLEM, folder=folder, reason=reason), _FIELD)
