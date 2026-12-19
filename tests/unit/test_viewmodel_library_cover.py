"""The cover of a training on the Library page: the user's choice, else the best picture found
(M5r4)."""

from pathlib import Path

from anima_merger.i18n import set_language
from anima_merger.library.model import LibraryIndex, PictureFacts, PictureLora
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.library.runs import Run, runs_of
from anima_merger.viewmodel.library_cover import Cover, cover_caption, cover_of
from tests.unit.library_index_helpers import facts, run_record

EPOCH1 = Path("/l/acl/acl-000001.safetensors")
FINAL = Path("/l/acl/acl.safetensors")


def found(name: str, kind: str, file: Path | None, how: str, **more: object) -> FoundPicture:
    picture = PictureFacts.model_validate(
        {"path": Path(f"/p/{name}"), "size": 1, "mtime_ns": 1, "kind": kind, **more}
    )
    return FoundPicture(picture, file, how)  # type: ignore[arg-type]


BESIDE_1 = found("acl-000001.png", "beside", EPOCH1, "beside")
BESIDE_FINAL = found("acl.png", "beside", FINAL, "beside")
SAMPLE = found("s.png", "sample", EPOCH1, "sample", epoch=1)
MADE_SURE = found("m.png", "generated", FINAL, "sha256", loras=(PictureLora(name="acl"),))
MADE_GUESS = found("g.png", "generated", FINAL, "name", loras=(PictureLora(name="acl"),))


def run(cover: Path | None = None) -> Run:
    record = run_record("/l/acl").model_copy(update={"cover": cover})
    index = LibraryIndex(
        files=(facts(str(EPOCH1), epoch=1), facts(str(FINAL), epoch=2)),
        runs=(record,),
    )
    return runs_of(index)[0]


def test_without_pictures_there_is_no_cover() -> None:
    cover = cover_of(run(), ())

    assert cover == Cover(picture=None, chosen=False, lost=False, count=0)
    assert "No picture" in cover_caption(cover)


def test_a_picture_beside_the_shown_epoch_comes_first() -> None:
    cover = cover_of(run(), (BESIDE_1, BESIDE_FINAL, SAMPLE, MADE_SURE))

    assert cover.picture is BESIDE_FINAL  # the last epoch is the one shown
    assert not cover.chosen and cover.count == 4


def test_a_sample_comes_before_a_picture_made_with_the_lora() -> None:
    assert cover_of(run(), (MADE_SURE, SAMPLE)).picture is SAMPLE


def test_a_certain_picture_comes_before_a_probable_one() -> None:
    assert cover_of(run(), (MADE_GUESS, MADE_SURE)).picture is MADE_SURE


def test_the_users_choice_wins() -> None:
    cover = cover_of(run(cover=Path("/p/m.png")), (BESIDE_FINAL, MADE_SURE))

    assert cover.picture is MADE_SURE and cover.chosen and not cover.lost
    assert "chose" in cover_caption(cover)


def test_a_chosen_picture_that_is_gone_falls_back_and_says_so() -> None:
    cover = cover_of(run(cover=Path("/p/gone.png")), (BESIDE_FINAL,))

    assert cover.picture is BESIDE_FINAL and cover.lost and not cover.chosen
    assert "gone" in cover_caption(cover)


def test_the_count_is_of_different_pictures() -> None:
    twice = found("acl.png", "beside", EPOCH1, "beside")

    assert cover_of(run(), (BESIDE_FINAL, twice)).count == 1


def test_the_caption_says_where_an_automatic_cover_comes_from() -> None:
    caption = cover_caption(cover_of(run(), (SAMPLE, MADE_SURE)))

    assert "Automatic" in caption and "Sample of epoch 1" in caption and "2 pictures" in caption


def test_the_caption_is_in_italian() -> None:
    set_language("it")

    caption = cover_caption(cover_of(run(), (SAMPLE,)))

    assert "automatica" in caption and "1 immagine" in caption
