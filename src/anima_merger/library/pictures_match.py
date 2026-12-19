"""Which pictures of the index show which file of a training (`pictures_of_run`).

- beside: a picture in the folder of a file with its name shows that file (certain);
- sample: a sample in the `sample` folder of the training, with its name as run name, shows the
  epoch of its number (the file whose `ss_epoch`, else whose `-0000NN` suffix, is that number);
  a sample of an epoch whose file is gone, or one made by steps, shows the training (`file`
  None). A sample without run name in its file name is not matched: nothing says whose it is;
- generated: an image made with a LoRA shows that file when both SHA-256 are known and equal
  (certain), or, when one of them is not known, when the file name is the same (probable: two
  different files may have the same name). Equal names with two different hashes do not match.

Order: the pictures beside, then the samples by epoch, then the generated images newest first.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from anima_merger.library.model import FileFacts, LibraryIndex, PictureFacts, PictureLora
from anima_merger.library.picture_facts import plain_name
from anima_merger.library.pictures_scan import SAMPLE_FOLDER, picture_stems
from anima_merger.library.runs import Run

# civitai: an image of the Civitai answer about this file (civitai-probable: the answer gave no
# SHA-256 to compare), `library.civitai_pictures`
PictureHow = Literal["beside", "sample", "sha256", "name", "civitai", "civitai-probable"]
_PROBABLE: Final = frozenset({"name", "civitai-probable"})

_LAST: Final = 1 << 62


@dataclass(frozen=True)
class FoundPicture:
    picture: PictureFacts
    file: Path | None  # the file it shows; None: the training, no file of it in particular
    how: PictureHow
    level: int | None = None  # of an image of Civitai: 1 PG, 2 PG-13, 4 R, 8 X, 16 XXX

    @property
    def certain(self) -> bool:
        return self.how not in _PROBABLE


def _number(facts: FileFacts) -> int | None:
    return facts.epoch if facts.epoch is not None else facts.suffix


def _beside(picture: PictureFacts, run: Run) -> list[FoundPicture]:
    stems = picture_stems(picture.path.name)
    return [
        FoundPicture(picture, item.path, "beside")
        for item in run.files
        if item.path.parent == picture.path.parent and item.path.stem in stems
    ]


def _sample(picture: PictureFacts, run: Run) -> list[FoundPicture]:
    folder = picture.path.parent
    same_run = picture.run_name == plain_name(run.name)
    if folder.name != SAMPLE_FOLDER or folder.parent != run.folder or not same_run:
        return []
    shown = (
        None
        if picture.epoch is None
        else next((item.path for item in run.files if _number(item) == picture.epoch), None)
    )
    return [FoundPicture(picture, shown, "sample")]


def _how(lora: PictureLora, item: FileFacts) -> PictureHow | None:
    if lora.sha256 is not None and item.sha256 is not None:
        return "sha256" if lora.sha256 == item.sha256 else None
    return "name" if lora.name == plain_name(item.name) else None


def _generated(picture: PictureFacts, run: Run) -> list[FoundPicture]:
    found: dict[Path, FoundPicture] = {}
    for item in run.files:
        for lora in picture.loras:
            how = _how(lora, item)
            if how is not None and (item.path not in found or how == "sha256"):
                found[item.path] = FoundPicture(picture, item.path, how)
    return list(found.values())


def _matches(picture: PictureFacts, run: Run) -> list[FoundPicture]:
    if picture.kind == "beside":
        return _beside(picture, run)
    if picture.kind == "sample":
        return _sample(picture, run)
    return _generated(picture, run)


def pictures_of_run(index: LibraryIndex, run: Run) -> tuple[FoundPicture, ...]:
    """The pictures of the index that show `run` or one of its files (see the module text)."""
    order = {item.path: number for number, item in enumerate(run.files)}

    def key(found: FoundPicture) -> tuple[int, int, int, str]:
        place = _LAST if found.file is None else order[found.file]
        picture = found.picture
        if picture.kind == "beside":
            return 0, place, 0, picture.path.name
        if picture.kind == "sample":
            epoch = _LAST if picture.epoch is None else picture.epoch
            return 1, epoch, picture.steps or 0, picture.path.name
        return 2, -picture.mtime_ns, place, picture.path.name

    found = [match for picture in index.pictures for match in _matches(picture, run)]
    return tuple(sorted(found, key=key))
