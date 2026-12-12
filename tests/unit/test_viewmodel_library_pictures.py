from pathlib import Path

from anima_merger.library.model import PictureFacts, PictureLora
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.viewmodel.library_detail import CERTAIN, PROBABLE
from anima_merger.viewmodel.library_pictures import (
    MAX_SHOWN,
    PictureCard,
    picture_cards,
    pictures_note,
)

FINAL = Path("/l/acl/acl.safetensors")
EPOCH2 = Path("/l/acl/acl-000002.safetensors")


def _found(name: str, kind: str, file: Path | None, how: str, **more: object) -> FoundPicture:
    picture = PictureFacts.model_validate(
        {"path": Path(f"/p/{name}"), "size": 1, "mtime_ns": 1, "kind": kind, **more}
    )
    return FoundPicture(picture, file, how)  # type: ignore[arg-type]


BESIDE = _found("acl.png", "beside", FINAL, "beside")
SAMPLE = _found("s.png", "sample", EPOCH2, "sample", epoch=2, seed=42)
STEPS = _found("t.png", "sample", None, "sample", steps=500)
MADE = _found(
    "m.png",
    "generated",
    FINAL,
    "name",
    generator="Anima LoRA Studio",
    prompt="1girl, smile",
    seed=7,
    loras=(PictureLora(name="acl.safetensors"),),
)
FOUND = (BESIDE, SAMPLE, STEPS, MADE)


def test_only_the_pictures_of_the_selected_epoch_are_shown() -> None:
    cards = picture_cards(FOUND, FINAL, all_epochs=False)

    assert [card.path.name for card in cards] == ["acl.png", "m.png"]
    assert cards[0] == PictureCard(
        path=Path("/p/acl.png"),
        caption="Beside the file",
        details=(
            "Beside the file: a picture with the name of the LoRA file, put there by you or by "
            "the tool that downloaded it.\nReliability: certo\nFile: /p/acl.png"
        ),
        certain=True,
    )


def test_all_epochs_show_every_picture_with_its_epoch_file() -> None:
    cards = picture_cards(FOUND, FINAL, all_epochs=True)

    assert [card.caption for card in cards] == [
        "Beside the file\nacl.safetensors",
        "Sample of epoch 2\nacl-000002.safetensors",
        "Sample of step 500\nthe training",
        "Made by Anima LoRA Studio\nacl.safetensors",
    ]


def test_a_sample_and_an_image_made_by_name_say_what_they_know() -> None:
    sample, made = picture_cards((SAMPLE, MADE), EPOCH2, all_epochs=True)

    assert sample.details.startswith(
        "Sample made by the training tool at epoch 2 (seed 42), from its file name in the "
        "sample folder.\nReliability: certo"
    )
    assert made.details.startswith(
        "Made by Anima LoRA Studio with a LoRA of the same file name: it is probably this "
        "file, but another file may have the same name.\nPrompt: 1girl, smile\nSeed: 7\n"
        f"Reliability: {PROBABLE}"
    )
    assert not made.certain


def test_an_image_found_by_hash_is_certain() -> None:
    by_hash = _found("h.png", "generated", FINAL, "sha256", generator="Anima Merger Studio")

    (card,) = picture_cards((by_hash,), FINAL, all_epochs=False)

    assert card.certain and f"Reliability: {CERTAIN}" in card.details
    assert "the same SHA-256 as this file" in card.details


def test_without_a_selected_file_nothing_is_shown_unless_all_epochs() -> None:
    assert picture_cards(FOUND, None, all_epochs=False) == ()
    assert len(picture_cards(FOUND, None, all_epochs=True)) == len(FOUND)


def test_only_so_many_cards_are_made() -> None:
    many = tuple(
        _found(f"{number}.png", "beside", FINAL, "beside") for number in range(MAX_SHOWN + 5)
    )

    assert len(picture_cards(many, FINAL, all_epochs=False)) == MAX_SHOWN


def test_the_note_says_what_is_shown_and_where_pictures_are_looked_for() -> None:
    assert pictures_note(0, 0, all_epochs=False).startswith("No picture for this epoch.")
    assert pictures_note(0, 3, all_epochs=False).startswith(
        "No picture for this epoch; 3 for the whole training"
    )
    assert pictures_note(0, 0, all_epochs=True).startswith("No picture for this training.")
    assert pictures_note(2, 4, all_epochs=False) == "2 pictures."
    assert pictures_note(MAX_SHOWN + 1, MAX_SHOWN + 1, all_epochs=True) == (
        f"{MAX_SHOWN + 1} pictures; the first {MAX_SHOWN} are shown."
    )
