from pathlib import Path

from anima_merger.cli_library_pictures import MAX_PICTURE_LINES, picture_lines
from anima_merger.library.model import PictureFacts, PictureLora
from anima_merger.library.pictures_match import FoundPicture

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
