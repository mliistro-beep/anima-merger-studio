"""`blocks` through the real Pillow: small synthetic PNG cells (RGB and RGBA) go through the real
`blocks_draw` and `sheet_draw` path. Skipped where Pillow is not installed (the app venv has none:
it lives in the runtime venv)."""

import struct
from pathlib import Path

import pytest

from anima_merger.preview.blocks_files import (
    CSV_FILE,
    DIFF_KIND,
    DIFF_MARK,
    MARK_KEY,
    PNG_SIGNATURE,
)
from anima_merger.preview.blocks_scores import CSV_HEADER, DIFF_GAIN
from anima_merger.preview.grid_sheet_files import head_of
from anima_merger.preview.grid_sheet_job import (
    BlocksCell,
    BlocksSpec,
    SheetJob,
    SheetSpec,
    SheetTile,
)
from anima_merger.runtime_scripts import sheet_draw

Image = pytest.importorskip("PIL.Image")

pytestmark = pytest.mark.integration

WIDTH, HEIGHT = 8, 6
REFERENCE = (100, 100, 100)
GROUP = (110, 100, 100)  # a difference of 10 in red
OFF = (100, 140, 100)


def make_cells(folder: Path) -> BlocksSpec:
    """The reference as RGB, the group as RGBA (the alpha is not scored), the LoRA off as RGB."""
    (folder / "grid.json").write_text("{}")
    Image.new("RGB", (WIDTH, HEIGHT), REFERENCE).save(folder / "cell_01.png")
    Image.new("RGBA", (WIDTH, HEIGHT), (*GROUP, 7)).save(folder / "cell_02.png")
    Image.new("RGB", (WIDTH, HEIGHT), OFF).save(folder / "cell_03.png")
    return BlocksSpec(
        cells=(
            BlocksCell(file="cell_01.png", role="ref", label="ref", blocks="", value=""),
            BlocksCell(file="cell_02.png", role="group", label="g", blocks="0-1", value="0"),
            BlocksCell(file="cell_03.png", role="off", label="off", blocks="", value=""),
        )
    )


def make_job(folder: Path) -> SheetJob:
    spec = make_cells(folder)
    sheet = SheetSpec(
        file_name="sheet.jpg",
        header=("h",),
        columns=tuple(c.label for c in spec.cells),
        rows=("",),
        tiles=tuple(SheetTile(file=c.file, column=n, row=0) for n, c in enumerate(spec.cells)),
    )
    return SheetJob(folder=folder, tile_width=16, tile_height=12, sheets=(sheet,), blocks=spec)


def text_chunks(data: bytes) -> dict[bytes, bytes]:
    """The `tEXt` chunks of a PNG file by key, read by hand (not through Pillow)."""
    found: dict[bytes, bytes] = {}
    position = len(PNG_SIGNATURE)
    while position < len(data):
        (length,) = struct.unpack(">I", data[position : position + 4])
        kind = data[position + 4 : position + 8]
        body = data[position + 8 : position + 8 + length]
        if kind == b"tEXt":
            key, _, value = body.partition(b"\0")
            found[key] = value
        position += 12 + length
    return found


def run(job: SheetJob) -> tuple[int, list[tuple[str, str]]]:
    said: list[tuple[str, str]] = []
    code = sheet_draw.build_sheets(job, lambda kind, text: said.append((kind, text)))
    return code, said


def test_blocks_writes_marked_grey_differences_the_table_and_the_sheet_and_keeps_foreign_files(
    tmp_path: Path,
) -> None:
    job = make_job(tmp_path)

    code, said = run(job)

    assert code == 0, said
    with Image.open(tmp_path / "diff_02.png") as diff:
        assert diff.mode == "L" and diff.size == (WIDTH, HEIGHT)
        assert set(diff.tobytes()) == {10 * DIFF_GAIN}  # 10 of difference in red, times the gain
    data = (tmp_path / "diff_02.png").read_bytes()
    assert text_chunks(data) == {MARK_KEY: DIFF_MARK}
    assert DIFF_KIND.is_ours(head_of(tmp_path / "diff_02.png") or b"")
    assert (tmp_path / CSV_FILE).read_text().splitlines()[0] == CSV_HEADER
    assert [kind for kind, _ in said] == ["DIFF", "DIFF", "CSV", "SCORE", "SCORE", "SCORE", "SHEET"]
    with Image.open(tmp_path / "sheet.jpg") as sheet:
        assert sheet.format == "JPEG"

    code, said = run(job)  # again: our own files are replaced

    assert code == 0, said


def test_a_foreign_file_with_the_name_of_a_difference_image_is_refused_and_kept(
    tmp_path: Path,
) -> None:
    job = make_job(tmp_path)
    Image.new("RGB", (3, 3), (1, 2, 3)).save(tmp_path / "diff_02.png")  # the user's own picture
    theirs = (tmp_path / "diff_02.png").read_bytes()

    code, said = run(job)

    assert code == 1 and said[-1][0] == "ERROR" and "diff_02.png" in said[-1][1]
    assert (tmp_path / "diff_02.png").read_bytes() == theirs
    assert not (tmp_path / "diff_02.png.partial").exists()
