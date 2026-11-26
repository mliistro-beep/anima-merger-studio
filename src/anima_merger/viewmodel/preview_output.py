"""The image file Start gives `generate --out` (no Qt).

The page names the file itself, so that it knows where the image is without reading it back from
the `Image written:` line: that line is made safe to show (`safe_text`, then `clean_line` of the
events), so a path with control or invisible characters would not match the real file. The name
is the one `generate` would choose (`cli_generate_output.resolve_output`: the folder of the images
of the settings, else the `generated` folder, then model, seed and time, `-2`, `-3`, ... when it
is taken). That folder is made here, as the script would make it, because the command takes a
given `--out` only in an existing folder. The file of the form, when there is one, is used as it
is; the command checks it again.
"""

import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from anima_merger.cli_generate_context import Context, load_context
from anima_merger.cli_generate_output import resolve_output
from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.viewmodel.preview_form import (
    DEFAULTS,
    InvalidPreviewForm,
    PreviewForm,
    parse_seed,
    preview_target,
)

_FIELD = "out"
_FOLDER_MODE = 0o755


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
    stem = Path(form.checkpoint.strip()).stem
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
        raise InvalidPreviewForm(str(problem), _FIELD) from problem
    _make_folder(path.parent)
    return Path(os.path.abspath(path))


def _make_folder(folder: Path) -> None:
    try:
        folder.mkdir(mode=_FOLDER_MODE, parents=True, exist_ok=True)
    except OSError as problem:
        raise InvalidPreviewForm(
            t(
                "The folder for the images could not be made: {folder} ({reason}). Choose another "
                "folder for the images in the settings, or an Image file in Advanced",
                folder=folder,
                reason=problem.strerror or type(problem).__name__,
            ),
            _FIELD,
        ) from problem
