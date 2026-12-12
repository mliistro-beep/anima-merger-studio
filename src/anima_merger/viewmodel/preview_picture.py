"""The settings of a picture, made into the form of the Preview page, Image mode (no Qt).

`find_picture` reads the PNG (the settings of this app, or the `parameters` of A1111 / Forge) and
looks on disk for the checkpoint, the sources of a temporary merge and the LoRAs it names
(`named_files`): it looks at the disk, so the page calls it off the window's thread.
`picture_form` then gives the form (decisions of the user, M4.9c): every value the picture says
replaces the one of the form, every value it does not say (or that cannot be used) is kept; a
model not found leaves its field empty, and the note names it; a temporary merge is made again
only when all its sources are found. The prompt of a picture is the one that was sent, templates
and trigger words included, so the templates are emptied and the LoRAs get no trigger words.
`picture_question` asks first when a prompt the user wrote or LoRAs of the list would be lost.
"""

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.library.named_files import Found, KnownFile, find_named
from anima_merger.preview.png_settings import read_picture_settings
from anima_merger.preview.png_settings_model import NamedFile, PictureSettings, SettingsMerge
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.history_add import library_known
from anima_merger.viewmodel.merge_form import WeightsChoice
from anima_merger.viewmodel.preview_form import MAX_PAGE_LORAS, PreviewForm
from anima_merger.viewmodel.preview_formats import CUSTOM, format_of
from anima_merger.viewmodel.preview_handoff import lost_loras
from anima_merger.viewmodel.preview_merge import TemporaryMerge


class PictureNotUsable(AnimaMergerError):
    """The picture cannot fill the Preview page; the message says why and what to do."""


@dataclass(frozen=True)
class PictureFound:
    """The settings of the picture at `path` and the files found for what it names (None: not
    found), in the order the settings name them."""

    path: Path
    settings: PictureSettings
    checkpoint: Found | None
    loras: tuple[Found | None, ...]
    merge_sources: tuple[Found | None, ...]


@dataclass(frozen=True)
class PictureForm:
    """The form to show, the note that says where it comes from and what was not carried, and
    what the form shown now would lose."""

    form: PreviewForm
    note: str
    lost_loras: tuple[str, ...]
    prompt_lost: bool


def _find(
    file: NamedFile | None, known: Sequence[KnownFile], folders: Sequence[Path]
) -> Found | None:
    return None if file is None else find_named(file, known, folders)


def find_picture(
    path: Path, *, known: Sequence[KnownFile], folders: Sequence[Path]
) -> PictureFound:
    """The settings of the PNG at `path` and the files they name, looked for among `known`, in
    the folder of the picture, then in `folders`. PictureNotUsable when it cannot be read or
    holds no settings."""
    try:
        settings = read_picture_settings(path)
    except OSError as error:
        raise PictureNotUsable(
            t(
                "{name}: the picture cannot be read ({error}). It may have been moved or deleted.",
                name=path.name,
                error=error.strerror or type(error).__name__,
            )
        ) from error
    if settings is None:
        raise PictureNotUsable(
            t(
                "{name}: the picture holds no settings of this app or of A1111 / Forge, so there "
                "is nothing to fill the Preview page with.",
                name=path.name,
            )
        )
    where = (path.parent, *folders)
    merge = settings.merge
    return PictureFound(
        path=path,
        settings=settings,
        checkpoint=_find(settings.checkpoint, known, where),
        loras=tuple(_find(lora.file, known, where) for lora in settings.loras),
        merge_sources=() if merge is None else tuple(_find(s, known, where) for s in merge.sources),
    )


@dataclass(frozen=True)
class PictureRead:
    """What `read_picture` found, and why the LoRA Library could not be used ("" when it was)."""

    found: PictureFound
    problem: str


def picture_folders(form: PreviewForm) -> tuple[Path, ...]:
    """The folders of the models the form uses now, once each: where the models a picture names
    are looked for after the Library and the folder of the picture."""
    paths = [form.checkpoint, *(row.path for row in form.loras)]
    if form.merge is not None:
        paths.extend(form.merge.models)
    folders = (Path(os.path.abspath(path.strip())).parent for path in paths if path.strip())
    return tuple(dict.fromkeys(folders))


def read_picture(path: Path, settings_path: Path, folders: Sequence[Path]) -> PictureRead:
    """`find_picture` with the files of the LoRA Library of the settings in `settings_path`
    (it looks at the disk: off the window's thread). PictureNotUsable as `find_picture`."""
    known, problem = library_known(settings_path)
    return PictureRead(find_picture(path, known=known, folders=folders), problem)


# -- the form --------------------------------------------------------------------------------


def _number(value: float) -> str:
    """`4.5`, `3` (no `.0`)."""
    return f"{value:g}" if math.isfinite(value) else ""


@dataclass
class _Notes:
    """The lines of the note, gathered while the form is made (local to `picture_form`)."""

    missing: list[str] = field(default_factory=list)
    by_name: list[str] = field(default_factory=list)
    other: list[str] = field(default_factory=list)


def _weights(merge: SettingsMerge) -> WeightsChoice | None:
    if merge.weights is not None:
        return WeightsChoice(weights=merge.weights)
    if merge.preset is not None:
        return WeightsChoice(preset=merge.preset, low=merge.low, high=merge.high)
    if merge.random_seed is not None:
        return WeightsChoice(random_seed=merge.random_seed, low=merge.low, high=merge.high)
    return None


def _note_found(file: NamedFile, hit: Found | None, notes: _Notes) -> Path | None:
    if hit is None:
        notes.missing.append(file.name)
        return None
    if hit.reliability != "certo":
        notes.by_name.append(hit.path.name)
    return hit.path


def _model(
    current: PreviewForm, found: PictureFound, notes: _Notes
) -> tuple[str, TemporaryMerge | None]:
    """The checkpoint and the temporary merge of the form."""
    settings = found.settings
    merge = settings.merge
    if merge is not None:
        paths = [
            _note_found(file, hit, notes)
            for file, hit in zip(merge.sources, found.merge_sources, strict=True)
        ]
        if any(path is None for path in paths):
            notes.other.append(
                t(
                    "The temporary merge of the picture cannot be made again: not all its models "
                    "were found. Choose the model."
                )
            )
            return "", None
        models = tuple(str(path) for path in paths)
        made = TemporaryMerge(models, merge.method, _weights(merge), new_blocks=merge.new_blocks)
        return current.checkpoint, made
    if settings.checkpoint is None:
        return current.checkpoint, current.merge
    path = _note_found(settings.checkpoint, found.checkpoint, notes)
    return ("" if path is None else str(path)), None


def _loras(found: PictureFound, notes: _Notes) -> tuple[BakeLoraRow, ...]:
    rows: list[BakeLoraRow] = []
    scaled: list[str] = []
    for lora, hit in zip(found.settings.loras, found.loras, strict=True):
        path = _note_found(lora.file, hit, notes)
        if path is None:
            continue
        if lora.block_scale is not None:
            scaled.append(path.name)
        rows.append(BakeLoraRow(str(path), _number(lora.strength)))
    if scaled:
        notes.other.append(
            t(
                "The block scale of {names} is not carried: the Preview uses the whole LoRA, so "
                "the image may not match the picture.",
                names=", ".join(scaled),
            )
        )
    if len(rows) > MAX_PAGE_LORAS:
        notes.other.append(
            t(
                "The picture uses {count} LoRAs and the page takes {limit}: the first {limit} "
                "are in the list.",
                count=len(rows),
                limit=MAX_PAGE_LORAS,
            )
        )
    return tuple(rows[:MAX_PAGE_LORAS])


def _said(value: str | None, kept: str) -> str:
    return kept if value is None else value


def _with_values(current: PreviewForm, settings: PictureSettings) -> PreviewForm:
    """`current` with the numbers, the sampler and the size the picture says; the others kept."""
    size_format, width, height = current.size_format, current.width, current.height
    if settings.width is not None and settings.height is not None:
        size_format = format_of(settings.width, settings.height)
        custom = size_format == CUSTOM
        width = str(settings.width) if custom else ""
        height = str(settings.height) if custom else ""
    cfg, shift = settings.cfg, settings.flow_shift
    return replace(
        current,
        steps=_said(None if settings.steps is None else str(settings.steps), current.steps),
        cfg=_said(None if cfg is None else _number(cfg), current.cfg),
        flow_shift=_said(None if shift is None else _number(shift), current.flow_shift),
        seed=_said(None if settings.seed is None else str(settings.seed), current.seed),
        sampler=_said(settings.sampler, current.sampler),
        size_format=size_format,
        width=width,
        height=height,
    )


def _note(found: PictureFound, notes: _Notes) -> str:
    if found.settings.maker == "ours":
        first = t(
            "Filled from the picture {name}, made by this app (certo). Complete the form, then "
            "press Start.",
            name=found.path.name,
        )
    else:
        first = t(
            "Filled from the picture {name}, made by A1111 or Forge (probabile: another program "
            "may read the same settings differently). Complete the form, then press Start.",
            name=found.path.name,
        )
    parts = [first, *found.settings.notes]
    if notes.missing:
        parts.append(
            t(
                "Not found, so left out: {names}. Put them in the LoRA Library or beside the "
                "picture, or choose them by hand.",
                names=", ".join(dict.fromkeys(notes.missing)),
            )
        )
    if notes.by_name:
        parts.append(
            t(
                "Found by their name only (probabile: another file may have the same name): "
                "{names}.",
                names=", ".join(dict.fromkeys(notes.by_name)),
            )
        )
    parts.extend(notes.other)
    return " ".join(parts)


def picture_form(current: PreviewForm, found: PictureFound) -> PictureForm:
    """The form `current` with the settings of the picture `found`."""
    notes = _Notes()
    checkpoint, merge = _model(current, found, notes)
    loras = _loras(found, notes)
    settings = found.settings
    form = replace(
        _with_values(current, settings),
        checkpoint=checkpoint,
        merge=merge,
        prompt=settings.prompt,
        negative=settings.negative,
        prompt_template="",
        negative_template="",
        loras=loras,
    )
    return PictureForm(
        form=form,
        note=_note(found, notes),
        lost_loras=lost_loras(current.loras, loras),
        prompt_lost=_words_lost(current, settings),
    )


def _words_lost(current: PreviewForm, settings: PictureSettings) -> bool:
    """Whether words the user wrote (prompt, negative prompt, templates) would be replaced."""
    replaced = (
        (current.prompt, settings.prompt),
        (current.negative, settings.negative),
        (current.prompt_template, ""),
        (current.negative_template, ""),
    )
    return any(mine.strip() and mine.strip() != theirs.strip() for mine, theirs in replaced)


def picture_question(made: PictureForm) -> str | None:
    """What to ask before the form is replaced, or None when nothing the user chose is lost."""
    lost: list[str] = []
    if made.prompt_lost:
        lost.append(t("the prompts or templates you wrote"))
    if made.lost_loras:
        lost.append(t("these LoRAs: {names}", names=", ".join(made.lost_loras)))
    if not lost:
        return None
    return t(
        "The settings of the picture would replace {what} on the Preview page. Replace them? "
        "The other choices of that page stay.",
        what="; ".join(lost),
    )
