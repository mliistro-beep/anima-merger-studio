"""The cover of a training on the Library page (no Qt, M5r4).

The picture the user chose (Use as cover, in the Pictures tab) when Scan still finds it; else
the best picture found for the training: beside a file before an image of Civitai, that before
a sample of the training tool, a sample before a picture made with the LoRA; then one of the
epoch shown; then a certain match before a probable one; then the order of `run_pictures`. A
chosen picture that is gone is said, and the cover falls back to the automatic one.
"""

from dataclasses import dataclass
from pathlib import Path

from anima_merger.i18n import t, tn
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.library.runs import Run
from anima_merger.viewmodel.library_pictures import picture_caption

_KIND_ORDER = {"beside": 0, "civitai": 1, "sample": 2, "generated": 3}


@dataclass(frozen=True)
class Cover:
    picture: FoundPicture | None
    chosen: bool  # the user's choice is shown
    lost: bool  # the user chose a picture that Scan no longer finds
    count: int  # the different pictures of the training


def _automatic(run: Run, found: tuple[FoundPicture, ...]) -> FoundPicture | None:
    shown = run.shown.path

    def rank(item: tuple[int, FoundPicture]) -> tuple[int, int, int, int]:
        order, picture = item
        kind = _KIND_ORDER.get(picture.picture.kind, len(_KIND_ORDER))
        return kind, 0 if picture.file == shown else 1, 0 if picture.certain else 1, order

    return min(enumerate(found), key=rank)[1] if found else None


def cover_of(run: Run, found: tuple[FoundPicture, ...]) -> Cover:
    """The cover of `run` among its pictures `found` (`pictures_of_run`)."""
    count = len({item.picture.path for item in found})
    wanted: Path | None = None if run.record is None else run.record.cover
    if wanted is not None:
        chosen = next((item for item in found if item.picture.path == wanted), None)
        if chosen is not None:
            return Cover(chosen, chosen=True, lost=False, count=count)
    return Cover(_automatic(run, found), chosen=False, lost=wanted is not None, count=count)


def cover_caption(cover: Cover) -> str:
    """What the cover is, under it: chosen or automatic (from where), and how many pictures."""
    if cover.picture is None and cover.lost:
        return t("The picture you chose is gone and no other picture was found.")
    if cover.picture is None:
        return t(
            "No picture for this training: Scan looks beside the files, in the sample folder "
            "and among the images of this app."
        )
    pictures = tn("{count} picture", "{count} pictures", cover.count)
    if cover.chosen:
        return t("The cover you chose. {pictures}.", pictures=pictures)
    where = picture_caption(cover.picture)
    if cover.lost:
        return t(
            "The picture you chose is gone; automatic cover: {where}. {pictures}.",
            where=where,
            pictures=pictures,
        )
    return t("Automatic cover: {where}. {pictures}.", where=where, pictures=pictures)
