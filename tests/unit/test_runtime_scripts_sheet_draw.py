"""The Pillow part of the sheets, with a fake Pillow: what is drawn where, how the sheet is
written, and what is said when it cannot be."""

import json
import sys
from pathlib import Path

import pytest

from anima_merger.preview.grid_sheet_files import (
    MAX_CELL_PIXELS,
    MAX_CELL_SIDE,
    SHEET_MARK,
    is_our_sheet,
    with_mark,
)
from anima_merger.preview.grid_sheet_job import SheetJob, SheetSpec, SheetTile
from anima_merger.preview.grid_sheet_layout import plan_sheet
from anima_merger.runtime_scripts import sheet_draw
from tests.unit import fake_pillow
from tests.unit.fake_pillow import CHAR_WIDTH, Pillow


@pytest.fixture
def pillow(monkeypatch: pytest.MonkeyPatch) -> type[Pillow]:
    return fake_pillow.install(monkeypatch)


def spec(
    name: str = "sheet.jpg", files: tuple[str, ...] = ("cell_01.png", "cell_02.png")
) -> SheetSpec:
    return SheetSpec(
        file_name=name,
        header=("model: a, 1024x1024",),
        columns=tuple(f"seed = {n}" for n, _ in enumerate(files, 1)),
        rows=("",),
        tiles=tuple(SheetTile(file=f, column=n, row=0) for n, f in enumerate(files)),
    )


def folder_of(
    tmp_path: Path, *sheets: SheetSpec, cells: tuple[str, ...] = ("cell_01.png", "cell_02.png")
) -> SheetJob:
    (tmp_path / "grid.json").write_text("{}")
    for name in cells:
        (tmp_path / name).write_bytes(b"png:" + name.encode())
    return SheetJob(folder=tmp_path, tile_width=100, tile_height=80, sheets=sheets or (spec(),))


def run(job: SheetJob) -> tuple[int, list[tuple[str, str]]]:
    said: list[tuple[str, str]] = []
    code = sheet_draw.build_sheets(job, lambda kind, text: said.append((kind, text)))
    return code, said


def record(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    start = data.index(b"{")
    return json.loads(data[start : data.rindex(b"\xff\xd9")])  # type: ignore[no-any-return]


def test_the_sheet_is_drawn_from_the_plan_and_written_as_a_marked_jpeg_of_quality_90(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    job = folder_of(tmp_path)

    code, said = run(job)

    assert code == 0 and said == [("SHEET", str(tmp_path / "sheet.jpg"))]
    written = (tmp_path / "sheet.jpg").read_bytes()
    assert is_our_sheet(written) and SHEET_MARK in written
    assert not (tmp_path / "sheet.jpg.partial").exists()
    plan = plan_sheet(
        job.sheets[0], (100, 80), lambda t: CHAR_WIDTH * len(t), sheet_draw.LINE_HEIGHT
    )
    shot = record(tmp_path / "sheet.jpg")
    assert shot["size"] == [plan.width, plan.height]
    assert (shot["format"], shot["quality"]) == ("JPEG", 90)
    assert [p[1] for p in shot["pastes"]] == [[100, 80], [100, 80]]  # type: ignore[attr-defined]
    texts = [d[2] for d in shot["drawn"] if d[0] == "text"]  # type: ignore[attr-defined]
    assert texts == ["model: a, 1024x1024", "seed = 1", "seed = 2"]


def test_the_font_has_a_size_and_an_older_pillow_without_sizes_gets_its_default(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    run(folder_of(tmp_path))
    assert pillow.font_calls == [{"size": sheet_draw.FONT_SIZE}]

    pillow.font_calls.clear()
    pillow.sized_fonts = False
    (tmp_path / "sheet.jpg").unlink()

    assert run(folder_of(tmp_path))[0] == 0
    assert pillow.font_calls == [{"size": sheet_draw.FONT_SIZE}, {}]


def test_a_missing_cell_is_a_grey_box_that_says_so(pillow: type[Pillow], tmp_path: Path) -> None:
    job = folder_of(tmp_path, cells=("cell_01.png",))

    code, _ = run(job)

    assert code == 0
    drawn = record(tmp_path / "sheet.jpg")["drawn"]
    assert [d for d in drawn if d[0] == "rectangle"]  # type: ignore[attr-defined]
    assert any(d[0] == "text" and d[2] == "missing" for d in drawn)  # type: ignore[attr-defined]


def test_a_cell_that_cannot_be_decoded_is_a_grey_box_that_says_so(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    job = folder_of(tmp_path)
    pillow.open_error = OSError("broken")

    code, _ = run(job)

    drawn = record(tmp_path / "sheet.jpg")["drawn"]
    assert code == 0 and sum(d[2] == "unreadable" for d in drawn if d[0] == "text") == 2  # type: ignore[attr-defined]


def test_a_cell_that_is_too_large_is_treated_as_missing(
    pillow: type[Pillow], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = folder_of(tmp_path)
    monkeypatch.setattr(sheet_draw, "MAX_CELL_BYTES", 3)

    run(job)

    drawn = record(tmp_path / "sheet.jpg")["drawn"]
    assert sum(d[2] == "missing" for d in drawn if d[0] == "text") == 2  # type: ignore[attr-defined]


def test_each_sheet_of_a_z_axis_is_written_and_said(pillow: type[Pillow], tmp_path: Path) -> None:
    job = folder_of(tmp_path, spec("sheet_z01.jpg"), spec("sheet_z02.jpg"))

    code, said = run(job)

    assert code == 0 and [text for _, text in said] == [
        str(tmp_path / "sheet_z01.jpg"), str(tmp_path / "sheet_z02.jpg"),
    ]  # fmt: skip


def test_our_own_earlier_sheet_is_replaced(pillow: type[Pillow], tmp_path: Path) -> None:
    job = folder_of(tmp_path)
    (tmp_path / "sheet.jpg").write_bytes(with_mark(fake_pillow.SOI_JFIF + b"old" + fake_pillow.EOI))

    code, _ = run(job)

    assert code == 0 and b"old" not in (tmp_path / "sheet.jpg").read_bytes()


def test_a_file_that_is_not_our_sheet_is_kept_and_the_error_is_said(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    job = folder_of(tmp_path)
    (tmp_path / "sheet.jpg").write_bytes(b"a picture of mine")

    code, said = run(job)

    assert code == 1 and said[0][0] == "ERROR" and "did not make" in said[0][1]
    assert (tmp_path / "sheet.jpg").read_bytes() == b"a picture of mine"
    assert not (tmp_path / "sheet.jpg.partial").exists()


def test_a_folder_that_is_not_a_grid_folder_gets_nothing(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    job = folder_of(tmp_path)
    (tmp_path / "grid.json").unlink()

    code, said = run(job)

    assert code == 1 and "not the folder of a grid" in said[0][1]
    assert not (tmp_path / "sheet.jpg").exists()


def test_a_write_that_fails_leaves_no_partial_file_and_no_sheet(
    pillow: type[Pillow], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = folder_of(tmp_path)

    def broken(partial: Path, final: Path) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(sheet_draw, "publish", broken)

    code, said = run(job)

    assert code == 1 and "No space left on device" in said[0][1]
    assert not (tmp_path / "sheet.jpg").exists() and not (tmp_path / "sheet.jpg.partial").exists()


def test_without_pillow_the_error_says_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = folder_of(tmp_path)
    monkeypatch.setitem(sys.modules, "PIL", None)

    code, said = run(job)

    assert code == 1 and "Pillow" in said[0][1] and "setup" in said[0][1]


def test_a_foreign_file_named_like_the_partial_sheet_is_never_deleted(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    job = folder_of(tmp_path)
    (tmp_path / "sheet.jpg.partial").write_bytes(b"not a sheet")

    code, said = run(job)

    assert code == 1 and "did not make" in said[0][1]
    assert (tmp_path / "sheet.jpg.partial").read_bytes() == b"not a sheet"


def _unreadable(tmp_path: Path) -> int:
    drawn = record(tmp_path / "sheet.jpg")["drawn"]
    return sum(d[2] == "unreadable" for d in drawn if d[0] == "text")  # type: ignore[attr-defined]


def test_a_cell_is_opened_as_png_only(pillow: type[Pillow], tmp_path: Path) -> None:
    job = folder_of(tmp_path)

    run(job)

    assert pillow.open_formats == [["PNG"], ["PNG"]]


def test_a_cell_with_too_many_pixels_is_unreadable_and_never_decoded(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    job = folder_of(tmp_path)
    side = MAX_CELL_SIDE
    pillow.sizes = {b"png:cell_01.png": (side, side + 1)}

    code, _ = run(job)

    assert code == 0 and _unreadable(tmp_path) == 1
    assert pillow.loads == 1  # only the other cell


def test_a_cell_with_too_many_pixels_in_total_is_unreadable(
    pillow: type[Pillow], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = folder_of(tmp_path)
    monkeypatch.setattr(sheet_draw, "MAX_CELL_PIXELS", 999_999)

    run(job)

    assert _unreadable(tmp_path) == 2 and pillow.loads == 0


def test_the_pixel_cap_is_set_while_a_cell_is_opened(pillow: type[Pillow], tmp_path: Path) -> None:
    run(folder_of(tmp_path))

    assert set(pillow.pixel_limit_during_open) == {MAX_CELL_PIXELS}


def test_a_decompression_bomb_warning_makes_the_cell_unreadable_without_a_global_filter(
    pillow: type[Pillow], tmp_path: Path
) -> None:
    import warnings

    job = folder_of(tmp_path)
    pillow.warn_on_open = True

    code, _ = run(job)

    assert code == 0 and _unreadable(tmp_path) == 2
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        warnings.warn("later", UserWarning, stacklevel=1)
    assert len(seen) == 1
