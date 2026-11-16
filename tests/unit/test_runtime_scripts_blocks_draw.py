"""The Pillow part of `blocks`: the cells are read, scored and compared, the difference images
and `blocks.csv` are written, and the sheet gets the captions (with a fake Pillow)."""

import json
from pathlib import Path

import pytest

from anima_merger.preview.blocks_files import DIFF_MARK, PNG_SIGNATURE
from anima_merger.preview.blocks_scores import CSV_HEADER, DIFF_GAIN
from anima_merger.preview.grid_sheet_files import MAX_CELL_PIXELS, MAX_CELL_SIDE
from anima_merger.preview.grid_sheet_job import (
    BlocksCell,
    BlocksSpec,
    SheetJob,
    SheetSpec,
    SheetTile,
)
from anima_merger.runtime_scripts import sheet_draw
from tests.unit import fake_pillow
from tests.unit.fake_pillow import Pillow

NAMES = ("cell_01.png", "cell_02.png", "cell_03.png")


@pytest.fixture
def pillow(monkeypatch: pytest.MonkeyPatch) -> type[Pillow]:
    return fake_pillow.install(monkeypatch)


def blocks_job(tmp_path: Path, names: tuple[str, ...] = NAMES) -> SheetJob:
    (tmp_path / "grid.json").write_text("{}")
    for name in names:
        (tmp_path / name).write_bytes(b"png:" + name.encode())
    cells = (
        BlocksCell(file=NAMES[0], role="ref", label="ref", blocks="", value=""),
        BlocksCell(file=NAMES[1], role="group", label="blocks 0-1 @0", blocks="0-1", value="0"),
        BlocksCell(file=NAMES[2], role="off", label="off", blocks="", value=""),
    )
    sheet = SheetSpec(
        file_name="sheet.jpg",
        header=("h",),
        columns=tuple(c.label for c in cells),
        rows=("",),
        tiles=tuple(SheetTile(file=c.file, column=n, row=0) for n, c in enumerate(cells)),
    )
    return SheetJob(
        folder=tmp_path,
        tile_width=100,
        tile_height=80,
        sheets=(sheet,),
        blocks=BlocksSpec(cells=cells),
    )


def give_pixels(pillow: type[Pillow], *pixels: bytes) -> None:
    for name, data in zip(NAMES, pixels, strict=True):
        key = b"png:" + name.encode()
        pillow.sizes[key] = (2, 1)
        pillow.pixels[key] = data


def standard_pixels(pillow: type[Pillow]) -> None:
    give_pixels(
        pillow,
        bytes([100, 100, 100, 100, 100, 100]),
        bytes([110, 100, 100, 100, 100, 100]),
        bytes([100, 140, 100, 100, 100, 120]),
    )


def run(job: SheetJob) -> tuple[int, list[tuple[str, str]]]:
    said: list[tuple[str, str]] = []
    code = sheet_draw.build_sheets(job, lambda kind, text: said.append((kind, text)))
    return code, said


def test_the_cells_are_scored_and_every_output_is_said_before_the_sheet(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    standard_pixels(pillow)

    code, said = run(blocks_job(tmp_path))

    assert code == 0
    assert said == [
        ("DIFF", str(tmp_path / "diff_02.png")),
        ("DIFF", str(tmp_path / "diff_03.png")),
        ("CSV", str(tmp_path / "blocks.csv")),
        ("SCORE", "cell_01.png 0.000000 0.000000 0.000000"),
        ("SCORE", "cell_02.png 1.666667 50.000000 0.166667"),
        ("SCORE", "cell_03.png 10.000000 100.000000 1.000000"),
        ("SHEET", str(tmp_path / "sheet.jpg")),
    ]


def test_a_difference_image_is_a_marked_grey_png_of_the_size_of_the_cells(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    standard_pixels(pillow)

    run(blocks_job(tmp_path))

    written = (tmp_path / "diff_02.png").read_bytes()
    assert written.startswith(PNG_SIGNATURE) and DIFF_MARK in written
    assert pillow.modes == ["L", "L"]
    assert pillow.pngs[0] == ((2, 1), bytes([10 * DIFF_GAIN, 0]))
    assert not (tmp_path / "diff_02.png.partial").exists()


def test_the_table_has_a_row_for_every_cell(pillow: type[Pillow], tmp_path: Path) -> None:
    standard_pixels(pillow)

    run(blocks_job(tmp_path))

    lines = (tmp_path / "blocks.csv").read_text().splitlines()
    assert lines[0] == CSV_HEADER
    assert lines[2] == "2,blocks 0-1 @0,0-1,0,1.667,50.00,0.1667"
    assert len(lines) == 4


def test_the_sheet_shows_the_difference_images_with_the_scores_under_each_cell(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    standard_pixels(pillow)

    run(blocks_job(tmp_path))

    shot = json.loads(
        (tmp_path / "sheet.jpg").read_bytes()[
            (tmp_path / "sheet.jpg").read_bytes().index(b"{") : -2
        ]
    )
    texts = [d[2] for d in shot["drawn"] if d[0] == "text"]
    assert "reference" in texts and "share 17%" in texts
    assert any(text.startswith("diff 1.7") for text in texts)
    assert len(shot["pastes"]) == 5  # three cells, two difference images


def test_a_second_run_replaces_our_own_files(pillow: type[Pillow], tmp_path: Path) -> None:
    standard_pixels(pillow)
    job = blocks_job(tmp_path)
    run(job)

    code, _ = run(job)

    assert code == 0


@pytest.mark.parametrize("name", ["diff_02.png", "blocks.csv"])
def test_a_file_of_the_user_with_one_of_our_names_is_kept_and_the_error_is_said(
    pillow: type[Pillow], tmp_path: Path, name: str
) -> None:
    standard_pixels(pillow)
    job = blocks_job(tmp_path)
    (tmp_path / name).write_bytes(b"mine")

    code, said = run(job)

    assert code == 1 and said[-1][0] == "ERROR" and "did not make" in said[-1][1]
    assert (tmp_path / name).read_bytes() == b"mine"
    assert not (tmp_path / "sheet.jpg").exists()


def test_a_cell_that_is_not_there_says_what_to_do(pillow: type[Pillow], tmp_path: Path) -> None:
    job = blocks_job(tmp_path, names=(NAMES[0], NAMES[2]))

    code, said = run(job)

    assert code == 1 and "cell_02.png" in said[-1][1] and "same command" in said[-1][1]
    assert not (tmp_path / "blocks.csv").exists()


def test_a_cell_that_cannot_be_decoded_says_what_to_do(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    job = blocks_job(tmp_path)
    pillow.open_error = OSError("broken")

    code, said = run(job)

    assert code == 1 and "cell_01.png" in said[-1][1] and "cannot be read" in said[-1][1]


def test_a_cell_that_does_not_fit_in_memory_says_what_to_do_instead_of_failing(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    job = blocks_job(tmp_path)
    pillow.open_error = MemoryError()

    code, said = run(job)

    assert code == 1 and said[-1][0] == "ERROR"
    assert "cell_01.png" in said[-1][1] and "not enough memory" in said[-1][1]
    assert "smaller width and height" in said[-1][1] and not (tmp_path / "blocks.csv").exists()


def test_every_difference_image_on_the_sheet_has_a_frame(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    standard_pixels(pillow)

    run(blocks_job(tmp_path))

    raw = (tmp_path / "sheet.jpg").read_bytes()
    shot = json.loads(raw[raw.index(b"{") : -2])
    frames = [d[1] for d in shot["drawn"] if d[0] == "frame"]
    assert len(frames) == 2 and all(w - x == 101 for x, _y, w, _h in frames)


def test_a_cell_with_too_many_pixels_is_refused_and_never_decoded(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    job = blocks_job(tmp_path)
    side = MAX_CELL_SIDE
    pillow.sizes = {b"png:cell_01.png": (side, side + 1)}

    code, said = run(job)

    assert code == 1 and "cannot be read" in said[-1][1] and pillow.loads == 0


def test_a_decompression_bomb_warning_is_a_cell_that_cannot_be_read(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    job = blocks_job(tmp_path)
    pillow.warn_on_open = True

    code, said = run(job)

    assert code == 1 and "cannot be read" in said[-1][1]


def test_cells_of_different_sizes_are_not_compared(pillow: type[Pillow], tmp_path: Path) -> None:
    standard_pixels(pillow)
    pillow.sizes[b"png:cell_02.png"] = (1, 2)

    code, said = run(blocks_job(tmp_path))

    assert code == 1 and "same size" in said[-1][1]


def test_the_cells_are_opened_as_png_only_and_the_pixel_cap_is_set(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    standard_pixels(pillow)

    run(blocks_job(tmp_path))

    assert pillow.open_formats[:3] == [["PNG"]] * 3
    assert set(pillow.pixel_limit_during_open) == {MAX_CELL_PIXELS}


def test_a_folder_that_is_not_a_grid_gets_no_score(pillow: type[Pillow], tmp_path: Path) -> None:
    job = blocks_job(tmp_path)
    (tmp_path / "grid.json").unlink()

    code, said = run(job)

    assert code == 1 and "not the folder of a grid" in said[0][1]
    assert not (tmp_path / "blocks.csv").exists()
