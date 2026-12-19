"""The pictures tab of the Library detail (no Qt): a card for each picture of the selected
epoch, or of the whole training, with what it is, how it was matched and how reliable that is.

Captions and details are plain text; the prompt comes from the picture's own metadata (escaped
when it was read).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.i18n import t, tn
from anima_merger.library.civitai_images import LEVEL_NAMES
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.viewmodel.library_detail import CERTAIN, PROBABLE

MAX_SHOWN: Final = 200


@dataclass(frozen=True)
class PictureCard:
    path: Path
    caption: str
    details: str
    certain: bool


def picture_caption(found: FoundPicture) -> str:
    """What a picture is, in a few words (the caption of its card)."""
    picture = found.picture
    if picture.kind == "beside":
        return t("Beside the file")
    if picture.kind == "sample" and picture.epoch is not None:
        return t("Sample of epoch {epoch}", epoch=picture.epoch)
    if picture.kind == "sample":
        return t("Sample of step {steps}", steps=picture.steps)
    if picture.kind == "civitai":
        return t(
            "From Civitai ({site}), level {level}",
            site=picture.generator or "Civitai",
            level=_level(found),
        )
    return t("Made by {generator}", generator=picture.generator or "?")


def _level(found: FoundPicture) -> str:
    return "?" if found.level is None else LEVEL_NAMES.get(found.level, "?")


def _civitai_what(found: FoundPicture) -> str:
    site = found.picture.generator or "Civitai"
    if found.certain:
        return t(
            "Image published on {site} for the model version that has this very file (Civitai "
            "gave its SHA-256), downloaded by a search of this app.",
            site=site,
        )
    return t(
        "Image published on {site} for the model version Civitai answered for this file; the "
        "answer gave no SHA-256 to compare, so it is probably this file. Downloaded by a search "
        "of this app.",
        site=site,
    )


def _what(found: FoundPicture) -> str:
    picture = found.picture
    if picture.kind == "civitai":
        return _civitai_what(found)
    if picture.kind == "beside":
        return t(
            "Beside the file: a picture with the name of the LoRA file, put there by you or by "
            "the tool that downloaded it."
        )
    if picture.kind == "sample":
        when = (
            t("epoch {epoch}", epoch=picture.epoch)
            if picture.epoch is not None
            else t("step {steps}", steps=picture.steps)
        )
        seed = "" if picture.seed is None else t(" (seed {seed})", seed=picture.seed)
        return t(
            "Sample made by the training tool at {when}{seed}, from its file name in the "
            "sample folder.",
            when=when,
            seed=seed,
        )
    generator = picture.generator or "?"
    if found.how == "sha256":
        return t(
            "Made by {generator} with a LoRA that has the same SHA-256 as this file: it is "
            "this very file.",
            generator=generator,
        )
    return t(
        "Made by {generator} with a LoRA of the same file name: it is probably this file, but "
        "another file may have the same name.",
        generator=generator,
    )


def _details(found: FoundPicture) -> str:
    picture = found.picture
    lines = [_what(found)]
    if picture.kind == "civitai":
        lines.append(t("Level: {level} (the one Civitai gives the image)", level=_level(found)))
    if picture.prompt is not None:
        lines.append(t("Prompt: {prompt}", prompt=picture.prompt))
    if picture.seed is not None and picture.kind == "generated":
        lines.append(t("Seed: {seed}", seed=picture.seed))
    lines.append(t("Reliability: {label}", label=CERTAIN if found.certain else PROBABLE))
    lines.append(t("File: {path}", path=str(picture.path)))
    return "\n".join(lines)


def _card(found: FoundPicture, *, with_file: bool) -> PictureCard:
    caption = picture_caption(found)
    if with_file:
        owner = t("the training") if found.file is None else found.file.name
        caption = f"{caption}\n{owner}"
    return PictureCard(found.picture.path, caption, _details(found), found.certain)


def pictures_for(
    found: tuple[FoundPicture, ...], selected: Path | None, *, all_epochs: bool
) -> tuple[FoundPicture, ...]:
    """The pictures of the epoch `selected` (none without one), or all (`all_epochs`)."""
    if all_epochs:
        return found
    return () if selected is None else tuple(item for item in found if item.file == selected)


def picture_cards(
    found: tuple[FoundPicture, ...], selected: Path | None, *, all_epochs: bool
) -> tuple[PictureCard, ...]:
    """The cards of `pictures_for`, at most `MAX_SHOWN`."""
    shown = pictures_for(found, selected, all_epochs=all_epochs)
    return tuple(_card(item, with_file=all_epochs) for item in shown[:MAX_SHOWN])


def pictures_note(shown: int, of_run: int, *, all_epochs: bool) -> str:
    """What the tab says above the pictures: how many, or why there are none."""
    where = t(
        "Pictures are looked for by Scan: beside the LoRA files, in the sample folder of the "
        "training, and among the images of this app."
    )
    if shown == 0 and all_epochs:
        return t("No picture for this training.") + " " + where
    if shown == 0 and of_run:
        return t(
            "No picture for this epoch; {count} for the whole training: tick All epochs.",
            count=of_run,
        )
    if shown == 0:
        return t("No picture for this epoch.") + " " + where
    text = tn("{count} picture.", "{count} pictures.", shown)
    if shown > MAX_SHOWN:
        text = t("{count} pictures; the first {shown} are shown.", count=shown, shown=MAX_SHOWN)
    return text
