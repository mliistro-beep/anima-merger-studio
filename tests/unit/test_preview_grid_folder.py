"""The folder of a grid: grid.json, what a run finds there and how an earlier run is resumed."""

import errno
import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from anima_merger.preview.grid_axes import parse_axis
from anima_merger.preview.grid_cells import Cell, expand_cells, request_values
from anima_merger.preview.grid_folder import (
    GRID_FILE,
    MAX_GRID_FILE_BYTES,
    GridFolderError,
    grid_description,
    inspect_folder,
    write_grid_file,
)
from anima_merger.preview.noise_version import NOISE_VERSION
from anima_merger.preview.request import GenerationRequest, generation_request

A = Path("/secret-folder/a.safetensors")


def base(**more: object) -> GenerationRequest:
    values = {"checkpoint": A, "blocks": 28, "prompt": "a cat"}
    return generation_request({**values, **more})


def description(
    request: GenerationRequest | None = None, *specs: str
) -> tuple[dict[str, object], tuple[Cell, ...]]:
    request = request or base()
    given = specs or ("seed=1,2,3",)
    axes = tuple(parse_axis(flag, text) for flag, text in zip("xyz", given, strict=False))
    cells = expand_cells(request, axes, {})
    return grid_description(request, axes, cells, "1.2.3"), cells


def test_the_definition_names_files_and_never_a_folder() -> None:
    data, cells = description()

    assert data["definition"]["axes"] == [  # type: ignore[index]
        {"flag": "x", "name": "seed", "values": ["1", "2", "3"]}
    ]
    assert data["definition"]["base"]["checkpoint"] == "a.safetensors"  # type: ignore[index]
    assert data["cells"][1] == {  # type: ignore[index]
        "number": 2, "file": "cell_02.png", "values": {"seed": "2"},
    }  # fmt: skip
    assert data["version"] == "1.2.3"
    assert "secret-folder" not in json.dumps(data["definition"])
    assert len(cells) == 3


def test_a_merge_and_the_loras_are_described_by_file_name() -> None:
    request = generation_request(
        {
            "checkpoint": A, "blocks": 28, "prompt": "p",
            "loras": [{"path": Path("/x/s.safetensors"), "strength": 0.5}],
            "merge": {"sources": (A, Path("/y/b.safetensors")), "method": "weighted_sum",
                      "weights": "global=0.5"},
        }
    )  # fmt: skip

    data, _ = description(request)

    text = json.dumps(data["definition"])
    assert '"s.safetensors"' in text and '"b.safetensors"' in text
    assert "/x/" not in text and "/y/" not in text


def test_a_new_folder_has_nothing_done(tmp_path: Path) -> None:
    data, cells = description()

    state = inspect_folder(tmp_path / "grid", data, cells)

    assert state.done == () and state.exists is False


def test_an_empty_existing_folder_is_used(tmp_path: Path) -> None:
    data, cells = description()

    state = inspect_folder(tmp_path, data, cells)

    assert state.done == () and state.exists is True


def test_a_folder_with_other_files_and_no_grid_is_refused(tmp_path: Path) -> None:
    (tmp_path / "photo.png").write_bytes(b"x")
    data, cells = description()

    with pytest.raises(GridFolderError, match="not empty"):
        inspect_folder(tmp_path, data, cells)


def test_a_file_in_place_of_the_folder_is_refused(tmp_path: Path) -> None:
    (tmp_path / "grid").write_bytes(b"x")
    data, cells = description()

    with pytest.raises(GridFolderError, match="not a folder"):
        inspect_folder(tmp_path / "grid", data, cells)


def test_writing_the_grid_file_makes_the_folder_and_leaves_no_partial(tmp_path: Path) -> None:
    data, _ = description()
    folder = tmp_path / "new"

    write_grid_file(folder, data)

    assert json.loads((folder / GRID_FILE).read_text()) == data
    assert sorted(path.name for path in folder.iterdir()) == [GRID_FILE]


def test_the_same_definition_resumes_and_skips_the_cells_that_exist(tmp_path: Path) -> None:
    data, cells = description()
    write_grid_file(tmp_path, data)
    (tmp_path / "cell_01.png").write_bytes(b"png")
    (tmp_path / "cell_03.png").write_bytes(b"png")

    state = inspect_folder(tmp_path, data, cells)

    assert state.done == (1, 3) and state.has_definition is True


def test_a_resumed_definition_does_not_depend_on_the_version_of_the_app(tmp_path: Path) -> None:
    data, cells = description()
    write_grid_file(tmp_path, {**data, "version": "0.0.1"})

    assert inspect_folder(tmp_path, data, cells).done == ()


def test_another_definition_is_refused_and_the_folder_is_not_touched(tmp_path: Path) -> None:
    data, cells = description()
    write_grid_file(tmp_path, data)
    other, other_cells = description(base(prompt="a dog"))
    before = (tmp_path / GRID_FILE).read_text()

    with pytest.raises(GridFolderError, match="another folder"):
        inspect_folder(tmp_path, other, other_cells)
    with pytest.raises(GridFolderError, match="different"):
        write_grid_file(tmp_path, other)

    assert (tmp_path / GRID_FILE).read_text() == before


def test_a_grid_file_that_cannot_be_read_is_refused(tmp_path: Path) -> None:
    (tmp_path / GRID_FILE).write_text("not json")
    data, cells = description()

    with pytest.raises(GridFolderError, match="cannot be read"):
        inspect_folder(tmp_path, data, cells)


def test_an_unfinished_image_of_an_earlier_run_is_refused_not_removed(tmp_path: Path) -> None:
    data, cells = description()
    write_grid_file(tmp_path, data)
    leftover = tmp_path / "cell_02.png.partial"
    leftover.write_bytes(b"half")

    with pytest.raises(GridFolderError, match="cell_02.png.partial"):
        inspect_folder(tmp_path, data, cells)

    assert leftover.read_bytes() == b"half"


def test_a_partial_of_the_grid_file_of_someone_else_stops_the_write(tmp_path: Path) -> None:
    data, _ = description()
    (tmp_path / f"{GRID_FILE}.partial").write_bytes(b"theirs")

    with pytest.raises(GridFolderError, match="partial"):
        write_grid_file(tmp_path, data)

    assert not (tmp_path / GRID_FILE).exists()
    assert (tmp_path / f"{GRID_FILE}.partial").read_bytes() == b"theirs"


def test_the_same_definition_written_again_changes_nothing(tmp_path: Path) -> None:
    data, _ = description()
    write_grid_file(tmp_path, data)
    stamp = os.stat(tmp_path / GRID_FILE).st_ino

    write_grid_file(tmp_path, data)

    assert os.stat(tmp_path / GRID_FILE).st_ino == stamp


def test_a_folder_whose_parent_is_missing_cannot_be_made(tmp_path: Path) -> None:
    data, _ = description()

    with pytest.raises(GridFolderError, match="cannot be written"):
        write_grid_file(tmp_path / "missing" / "grid", data)


def test_a_link_in_place_of_the_folder_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "real"
    target.mkdir()
    (tmp_path / "link").symlink_to(target)
    data, cells = description()

    with pytest.raises(GridFolderError, match="not a folder"):
        inspect_folder(tmp_path / "link", data, cells)


def test_a_file_that_cannot_be_opened_is_a_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, _ = description()

    def refuse(*_args: object, **_kwargs: object) -> int:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "open", refuse)

    with pytest.raises(GridFolderError, match="Permission denied"):
        write_grid_file(tmp_path, data)


def test_a_name_taken_while_the_file_was_written_is_not_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, _ = description()

    def taken(*_args: object, **_kwargs: object) -> None:
        raise FileExistsError

    monkeypatch.setattr(os, "link", taken)

    with pytest.raises(GridFolderError, match="different grid"):
        write_grid_file(tmp_path, data)

    assert not (tmp_path / GRID_FILE).exists()


def test_a_failed_link_is_a_write_error_and_the_partial_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, _ = description()

    def full(*_args: object, **_kwargs: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "link", full)

    with pytest.raises(GridFolderError, match="No space left"):
        write_grid_file(tmp_path, data)

    assert list(tmp_path.iterdir()) == []


def test_a_partial_that_cannot_be_removed_does_not_hide_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, _ = description()

    def stuck(*_args: object, **_kwargs: object) -> None:
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(os, "unlink", stuck)

    write_grid_file(tmp_path, data)

    assert (tmp_path / GRID_FILE).is_file()


def test_a_grid_file_that_is_not_an_object_is_another_definition(tmp_path: Path) -> None:
    (tmp_path / GRID_FILE).write_text("[1, 2]")
    data, cells = description()

    with pytest.raises(GridFolderError, match="different grid"):
        inspect_folder(tmp_path, data, cells)


def test_the_folders_above_are_made_when_asked(tmp_path: Path) -> None:
    data, _ = description()
    folder = tmp_path / "images" / "grid"

    write_grid_file(folder, data, parents=True)

    assert (folder / GRID_FILE).is_file()


def test_the_files_hold_the_resolved_path_the_size_and_the_time_of_every_model(
    tmp_path: Path,
) -> None:
    files = make_files(tmp_path)
    request = generation_request(
        {
            "checkpoint": files["ckpt"], "blocks": 28, "prompt": "p",
            "loras": [{"path": files["lora"], "strength": 0.5}],
            "merge": {"sources": (files["ckpt"], files["b"]), "method": "weighted_sum",
                      "weights": "global=0.5"},
        }
    )  # fmt: skip

    data, _ = description(request)

    stored = {entry["role"]: entry for entry in data["files"]}  # type: ignore[attr-defined]
    assert set(stored) == {"checkpoint", "lora 1", "merge source 1", "merge source 2"}
    ckpt = files["ckpt"].stat()
    assert stored["checkpoint"] == {
        "role": "checkpoint", "path": str(files["ckpt"].resolve()),
        "size": ckpt.st_size, "mtime_ns": ckpt.st_mtime_ns,
    }  # fmt: skip


def test_a_model_axis_adds_its_files_and_resolves_relative_values_against_the_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = make_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    request = base(checkpoint=files["ckpt"])
    axis = parse_axis("x", "model=b.safetensors,c.safetensors")
    known = {Path(os.path.abspath(n)): 28 for n in ("b.safetensors", "c.safetensors")}
    cells = expand_cells(request, (axis,), known)

    data = grid_description(request, (axis,), cells, "1")

    paths = {e["role"]: e["path"] for e in data["files"]}  # type: ignore[attr-defined]
    assert paths["model axis value 1"] == str((tmp_path / "b.safetensors").resolve())
    assert paths["model axis value 2"] == str((tmp_path / "c.safetensors").resolve())


def make_files(folder: Path) -> dict[str, Path]:
    names = {"ckpt": "a.safetensors", "lora": "s.safetensors", "b": "b.safetensors"}
    made = {}
    for key, name in names.items():
        made[key] = folder / name
        made[key].write_bytes(b"x" * 10)
    (folder / "c.safetensors").write_bytes(b"y" * 5)
    return made


def with_files(tmp_path: Path, **more: object) -> tuple[Path, dict[str, Path], GenerationRequest]:
    files = make_files(tmp_path)
    grid = tmp_path / "grid"
    request = generation_request(
        {"checkpoint": files["ckpt"], "blocks": 28, "prompt": "p",
         "loras": [{"path": files["lora"], "strength": 0.5}], **more}
    )  # fmt: skip
    data, _ = description(request)
    write_grid_file(grid, data)
    return grid, files, request


def refused_after(tmp_path: Path, change: object, fragment: str) -> str:
    grid, files, request = with_files(tmp_path)
    assert callable(change)
    request = change(files, request)
    data, cells = description(request)

    with pytest.raises(GridFolderError) as caught:
        inspect_folder(grid, data, cells)
    with pytest.raises(GridFolderError):
        write_grid_file(grid, data)
    text = str(caught.value)
    assert fragment in text and "--out" in text and "put back" in text
    return text


def test_a_file_with_another_size_stops_the_resume_and_is_named(tmp_path: Path) -> None:
    def grow(files: dict[str, Path], request: GenerationRequest) -> GenerationRequest:
        files["lora"].write_bytes(b"x" * 11)
        return request

    text = refused_after(tmp_path, grow, "s.safetensors")

    assert "size" in text


def test_a_file_with_another_time_stops_the_resume(tmp_path: Path) -> None:
    def touch(files: dict[str, Path], request: GenerationRequest) -> GenerationRequest:
        info = files["ckpt"].stat()
        os.utime(files["ckpt"], ns=(info.st_atime_ns, info.st_mtime_ns + 5_000_000_000))
        return request

    text = refused_after(tmp_path, touch, "a.safetensors")

    assert "modified" in text


def test_a_file_of_the_same_name_in_another_folder_stops_the_resume(tmp_path: Path) -> None:
    def move(files: dict[str, Path], request: GenerationRequest) -> GenerationRequest:
        other = tmp_path / "other"
        other.mkdir()
        copy = other / "a.safetensors"
        copy.write_bytes(files["ckpt"].read_bytes())
        os.utime(copy, ns=(0, files["ckpt"].stat().st_mtime_ns))
        return generation_request({**request_values(request), "checkpoint": copy})

    text = refused_after(tmp_path, move, "a.safetensors")

    assert "another folder" in text or "path" in text


def test_the_same_files_resume(tmp_path: Path) -> None:
    grid, _, request = with_files(tmp_path)
    data, cells = description(request)

    assert inspect_folder(grid, data, cells).has_definition is True
    write_grid_file(grid, data)


def test_a_grid_file_without_the_files_is_another_grid(tmp_path: Path) -> None:
    grid, _, request = with_files(tmp_path)
    stored = json.loads((grid / GRID_FILE).read_text())
    del stored["files"]
    (grid / GRID_FILE).write_text(json.dumps(stored))
    data, cells = description(request)

    with pytest.raises(GridFolderError, match="different"):
        inspect_folder(grid, data, cells)


def test_a_grid_file_that_is_a_link_a_fifo_or_too_large_is_refused(tmp_path: Path) -> None:
    data, cells = description()
    target = tmp_path / "real.json"
    target.write_text("{}")
    cases: dict[str, Callable[[Path], object]] = {
        "link": lambda p: p.symlink_to(target),
        "fifo": lambda p: os.mkfifo(p),
        "large": lambda p: p.write_text(" " * (MAX_GRID_FILE_BYTES + 1)),
    }
    for name, make in cases.items():
        folder = tmp_path / name
        folder.mkdir()
        make(folder / GRID_FILE)

        with pytest.raises(GridFolderError, match="cannot be read"):
            inspect_folder(folder, data, cells)
        with pytest.raises(GridFolderError, match="cannot be read"):
            write_grid_file(folder, data)


def test_a_grid_file_nested_too_deep_is_refused_cleanly(tmp_path: Path) -> None:
    (tmp_path / GRID_FILE).write_text("[" * 200_000 + "]" * 200_000)
    data, cells = description()

    with pytest.raises(GridFolderError, match="cannot be read"):
        inspect_folder(tmp_path, data, cells)


@pytest.mark.parametrize("code", [errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP])
def test_a_drive_without_hard_links_is_said_and_nothing_is_renamed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    data, _ = description()

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(os, "link", refuse)

    with pytest.raises(GridFolderError, match="does not support hard links") as caught:
        write_grid_file(tmp_path, data)

    assert "--out" in str(caught.value)
    assert list(tmp_path.iterdir()) == []


def test_a_grid_file_without_the_entry_of_a_model_is_a_different_grid(tmp_path: Path) -> None:
    grid, _, request = with_files(tmp_path)
    stored = json.loads((grid / GRID_FILE).read_text())
    stored["files"] = [e for e in stored["files"] if e["role"] == "checkpoint"]
    (grid / GRID_FILE).write_text(json.dumps(stored))
    data, cells = description(request)

    with pytest.raises(GridFolderError, match="different"):
        inspect_folder(grid, data, cells)


def test_a_grid_file_that_grows_while_it_is_read_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.preview import grid_folder

    (tmp_path / GRID_FILE).write_text("{}")
    data, cells = description()
    monkeypatch.setattr(
        grid_folder, "read_job_bytes", lambda *_a, **_k: b" " * (MAX_GRID_FILE_BYTES + 1)
    )

    with pytest.raises(GridFolderError, match="cannot be read"):
        inspect_folder(tmp_path, data, cells)


def test_a_folder_with_only_the_lock_is_still_our_grid(tmp_path: Path) -> None:
    (tmp_path / "grid.lock").write_text("{}")
    data, cells = description()

    state = inspect_folder(tmp_path, data, cells)

    assert state.exists is True and state.has_definition is False


def test_a_block_scale_of_a_lora_is_part_of_the_definition_and_a_plain_lora_is_not() -> None:
    from anima_merger.preview.request import BlockScale

    request = generation_request(
        {
            "checkpoint": A, "blocks": 28, "prompt": "p",
            "loras": [
                {"path": Path("/x/s.safetensors"), "strength": 0.5,
                 "block_scale": BlockScale(blocks=(2, 3), value=0.1234567)},
                {"path": Path("/x/t.safetensors"), "strength": 1.0},
            ],
        }
    )  # fmt: skip

    data, _ = description(request)

    loras = data["definition"]["base"]["loras"]  # type: ignore[index]
    assert loras[0] == {
        "file": "s.safetensors", "strength": 0.5,
        "block_scale": {"blocks": [2, 3], "value": 0.1234567},
    }  # fmt: skip
    assert loras[1] == {"file": "t.safetensors", "strength": 1.0}


def _older(data: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in data.items() if key != "noise"}


def test_the_grid_file_says_which_noise_its_images_have() -> None:
    assert description()[0]["noise"] == NOISE_VERSION


@pytest.mark.parametrize("made", [0, 1])
def test_a_grid_begun_with_another_noise_is_not_resumed(tmp_path: Path, made: int) -> None:
    data, cells = description()
    write_grid_file(tmp_path, _older(data))
    for cell in cells[:made]:
        (tmp_path / cell.file_name).write_bytes(b"png")

    for attempt in (
        lambda: inspect_folder(tmp_path, data, cells),
        lambda: write_grid_file(tmp_path, data),
    ):
        with pytest.raises(GridFolderError, match="noise"):
            attempt()


def test_a_whole_grid_of_another_noise_can_still_have_its_sheet_made_again(tmp_path: Path) -> None:
    data, cells = description()
    write_grid_file(tmp_path, _older(data))
    for cell in cells:
        (tmp_path / cell.file_name).write_bytes(b"png")

    assert len(inspect_folder(tmp_path, data, cells).done) == len(cells)
    write_grid_file(tmp_path, data)
