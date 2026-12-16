from pathlib import Path

from anima_merger.cli_library_pictures import MAX_PICTURE_LINES, cover_line, picture_lines
from anima_merger.library.model import LibraryIndex, PictureFacts, PictureLora
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.library.runs import Run, runs_of
from tests.unit.library_index_helpers import facts, run_record

FILE = Path("/l/acl/acl.safetensors")


def _found(number: int, kind: str = "generated", how: str = "sha256") -> FoundPicture:
    picture = PictureFacts.model_validate(
        {
            "path": Path(f"/i/{number}.png"),
            "size": 1,
            "mtime_ns": 1,
            "kind": kind,
            "steps": 500 if kind == "sample" else None,
            "generator": "Anima LoRA Studio" if kind == "generated" else None,
            "loras": (PictureLora(name="acl.safetensors"),) if kind == "generated" else (),
        }
    )
    return FoundPicture(picture, None if kind == "sample" else FILE, how)  # type: ignore[arg-type]


def test_a_sample_by_steps_and_an_image_found_by_hash_are_described() -> None:
    lines = picture_lines((_found(1, "sample", "sample"), _found(2)), FILE)

    assert lines[1] == "  training: sample of step 500 (certain): /i/1.png"
    assert lines[2] == "* made by Anima LoRA Studio, same file (SHA-256, certain): /i/2.png"


def test_long_lists_are_cut_and_say_how_many_more() -> None:
    found = tuple(_found(number) for number in range(MAX_PICTURE_LINES + 3))

    lines = picture_lines(found, FILE)

    assert len(lines) == MAX_PICTURE_LINES + 2
    assert lines[-1] == "  ...and 3 more."


def _run(cover: Path | None) -> Run:
    record = run_record("/l/acl").model_copy(update={"cover": cover})
    return runs_of(LibraryIndex(files=(facts(str(FILE), epoch=1),), runs=(record,)))[0]


def test_the_cover_line_says_none_and_a_lost_choice() -> None:
    assert cover_line(_run(None), ()) == "Cover: none"
    assert cover_line(_run(Path("/i/gone.png")), ()) == (
        "Cover: none (the picture you chose is gone)"
    )
    lost = cover_line(_run(Path("/i/gone.png")), (_found(1),))
    assert lost.startswith("Cover: automatic, made by Anima LoRA Studio")
    assert "(the picture you chose is gone): /i/1.png" in lost
