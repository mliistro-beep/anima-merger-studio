"""The lines of `library show` about the pictures of a training (`library.pictures_match`)."""

from pathlib import Path
from typing import Final

from anima_merger.cli_format import safe_text
from anima_merger.library.civitai_images import LEVEL_NAMES
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.library.runs import Run
from anima_merger.viewmodel.library_cover import cover_of

MAX_PICTURE_LINES: Final = 30
NO_PICTURE: Final = (
    "Pictures: none found (beside the files, in the 'sample' folder of the training, or among "
    "the images of this app; 'scan' looks for them)."
)


def _what(found: FoundPicture) -> str:
    picture = found.picture
    if picture.kind == "civitai":
        level = "?" if found.level is None else LEVEL_NAMES.get(found.level, "?")
        how = "same file (SHA-256, certain)" if found.certain else "probable"
        return f"Civitai image ({level}), from {safe_text(picture.generator or '?')}, {how}"
    if picture.kind == "beside":
        return "beside the file (certain)"
    if picture.kind == "sample":
        step = f"epoch {picture.epoch}" if picture.epoch is not None else f"step {picture.steps}"
        seed = "" if picture.seed is None else f", seed {picture.seed}"
        return f"sample of {step}{seed} (certain)"
    how = "same file (SHA-256, certain)" if found.how == "sha256" else "same file name (probable)"
    text = f"made by {safe_text(picture.generator or '?')}, {how}"
    if picture.seed is not None:
        text += f", seed {picture.seed}"
    if picture.prompt is not None:
        text += f', prompt "{safe_text(picture.prompt)}"'
    return text


def _line(found: FoundPicture, selected: Path) -> str:
    if found.file == selected:
        return f"* {_what(found)}: {safe_text(str(found.picture.path))}"
    owner = "training" if found.file is None else safe_text(found.file.name)
    return f"  {owner}: {_what(found)}: {safe_text(str(found.picture.path))}"


def picture_lines(found: tuple[FoundPicture, ...], selected: Path) -> list[str]:
    """The pictures of a training; `*` marks those of the file `selected`."""
    if not found:
        return [NO_PICTURE]
    lines = [f"Pictures ({len(found)}): * marks those of this file"]
    lines += [_line(item, selected) for item in found[:MAX_PICTURE_LINES]]
    if len(found) > MAX_PICTURE_LINES:
        lines.append(f"  ...and {len(found) - MAX_PICTURE_LINES} more.")
    return lines


def cover_line(run: Run, found: tuple[FoundPicture, ...]) -> str:
    """Which picture shows the training: yours (set --cover) or the best one found."""
    cover = cover_of(run, found)
    lost = " (the picture you chose is gone)" if cover.lost else ""
    if cover.picture is None:
        return f"Cover: none{lost}"
    path = safe_text(str(cover.picture.picture.path))
    if cover.chosen:
        return f"Cover: yours, {path}"
    return f"Cover: automatic, {_what(cover.picture)}{lost}: {path}"
