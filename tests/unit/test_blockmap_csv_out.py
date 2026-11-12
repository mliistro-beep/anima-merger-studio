"""Block map outputs: per-file CSV, groups CSV, skipped CSV, info file and file hashes."""

import csv
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import anima_merger
from anima_merger.core import hashing as hashing_module
from anima_merger.core.blockmap import (
    BlockMapResult,
    CellKey,
    SkippedFile,
    SkipReason,
    block_map_paths,
)
from anima_merger.core.blockmap.csv_out import (
    file_columns,
    file_rows,
    group_rows,
    protected_files,
    skipped_rows,
    write_file_table,
    write_group_table,
    write_skipped_table,
)
from anima_merger.core.blockmap.groups import group_maps
from anima_merger.core.blockmap.info_out import info_document, write_info
from anima_merger.core.blockmap.labels import LoraLabels, read_labels
from anima_merger.core.hashing import HashError, hash_files, sha256_of_file
from anima_merger.core.io import open_regular
from anima_merger.core.jobs import Cancelled
from anima_merger.core.safe_write import SafeWriteError
from tests.st_files import write_raw
from tests.unit.blockmap_helpers import MLP, write_const_lora

NOW = datetime(2026, 5, 1, 12, 30, 45, tzinfo=UTC)


def read_csv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


class Scene:
    """Two training folders (one labeled style/artist, one unlabeled), one broken file."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "loras"
        (self.root / "styled").mkdir(parents=True)
        (self.root / "plain").mkdir()
        write_const_lora(
            self.root / "styled" / "e1.safetensors", {MLP: 0.5}, metadata={"ss_epoch": "1"}
        )
        write_const_lora(
            self.root / "styled" / "e2.safetensors",
            {"blocks.1.self_attn.q_proj": 0.5},
            metadata={"ss_epoch": "2"},
            rank=8,
        )
        write_const_lora(self.root / "plain" / "a.safetensors", {MLP: 0.5})
        write_raw(self.root / "plain" / "broken.safetensors", b"not safetensors at all")
        self.labels_path = tmp_path / "labels.csv"
        self.labels_path.write_text(
            f"path,type,note\n{self.root / 'styled'},style,artist\n", encoding="utf-8"
        )
        self.labels = read_labels(self.labels_path)
        self.result: BlockMapResult = block_map_paths([self.root])
        self.out = tmp_path / "out"
        self.out.mkdir()


@pytest.fixture
def scene(tmp_path: Path) -> Scene:
    return Scene(tmp_path)


def test_file_columns_are_stable_and_named() -> None:
    columns = file_columns()
    assert columns[:12] == (
        "path",
        "folder",
        "type",
        "note",
        "epoch",
        "file_format",
        "rank_min",
        "rank_max",
        "dit_rank_max",
        "dit_norm",
        "text_encoder_norm",
        "extra_share",
    )
    assert columns[12:16] == (
        "component_self_attn",
        "component_cross_attn",
        "component_mlp",
        "component_adaln",
    )
    assert columns[16] == "block_00" and columns[43] == "block_27"
    assert columns[44] == "b00_self_attn" and columns[-1] == "b27_adaln"
    assert len(columns) == 12 + 4 + 28 + 112 == len(set(columns))
    assert file_columns(with_hash=True) == (*columns, "sha256")


def test_the_per_file_table_round_trips_through_csv_reader(scene: Scene) -> None:
    dest = write_file_table(scene.result.maps, scene.out / "files.csv", labels=scene.labels)
    rows = read_csv(dest)
    assert tuple(rows[0]) == file_columns()
    table = {Path(r[0]).name: dict(zip(rows[0], r, strict=True)) for r in rows[1:]}
    assert sorted(table) == ["a.safetensors", "e1.safetensors", "e2.safetensors"]
    e1, e2, plain = table["e1.safetensors"], table["e2.safetensors"], table["a.safetensors"]
    assert (e1["type"], e1["note"], e1["epoch"], e1["file_format"]) == (
        "style",
        "artist",
        "1",
        "kohya",
    )
    assert e1["folder"] == str(scene.root / "styled")
    assert (plain["type"], plain["note"], plain["epoch"]) == ("unlabeled", "", "")
    assert (e1["rank_min"], e1["rank_max"], e2["rank_max"]) == ("2", "2", "8")
    assert (e1["dit_rank_max"], e2["dit_rank_max"]) == ("2", "8")
    by_path = {m.path.name: m for m in scene.result.maps}
    m = by_path["e1.safetensors"]
    assert float(e1["dit_norm"]) == pytest.approx(m.dit_norm, rel=1e-9)
    assert float(e1["b05_mlp"]) == pytest.approx(1.0)
    assert float(e1["block_05"]) == pytest.approx(1.0)
    assert float(e1["component_mlp"]) == pytest.approx(1.0)
    assert float(e1["extra_share"]) == 0.0
    assert float(e2["b01_self_attn"]) == pytest.approx(1.0)
    assert "sha256" not in e1


def test_floats_are_written_with_ten_significant_digits(scene: Scene) -> None:
    rows = list(file_rows(scene.result.maps, scene.labels))
    header = rows[0]
    value = rows[1][header.index("dit_norm")]
    assert value == format(scene.result.maps[0].dit_norm, ".10g")


def test_file_hashes_are_streamed_and_added_as_a_column(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hashing_module, "CHUNK_BYTES", 7)
    paths = [m.path for m in scene.result.maps]
    hashes = hash_files(paths)
    for path in paths:
        assert hashes[path] == hashlib.sha256(path.read_bytes()).hexdigest()
    dest = write_file_table(
        scene.result.maps, scene.out / "files.csv", labels=scene.labels, hashes=hashes
    )
    rows = read_csv(dest)
    assert rows[0][-1] == "sha256"
    assert {Path(r[0]): r[-1] for r in rows[1:]} == hashes


def test_sha256_reads_in_chunks_never_the_whole_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 100)
    monkeypatch.setattr(hashing_module, "CHUNK_BYTES", 16)
    sizes: list[int] = []
    real_open = open_regular

    def spy(path: Path) -> tuple[Any, int]:
        opened, size = real_open(path)
        handle: Any = opened
        real_read = handle.read

        def read(size: int = -1) -> bytes:
            sizes.append(size)
            return real_read(size)  # type: ignore[no-any-return]

        handle.read = read
        return handle, size

    monkeypatch.setattr(hashing_module, "open_regular", spy)
    assert sha256_of_file(path) == hashlib.sha256(b"x" * 100).hexdigest()
    assert sizes and all(size == 16 for size in sizes)


def test_hashing_reports_progress_and_can_be_cancelled(scene: Scene) -> None:
    paths = [m.path for m in scene.result.maps]
    seen: list[tuple[int, int]] = []
    hash_files(paths, progress=lambda done, total: seen.append((done, total)))
    assert seen == [(1, 3), (2, 3), (3, 3)]
    with pytest.raises(Cancelled):
        hash_files(paths, cancel=lambda: True)


def test_an_unreadable_file_is_a_typed_error_and_no_table_is_written(scene: Scene) -> None:
    gone = scene.root / "plain" / "a.safetensors"
    paths = [m.path for m in scene.result.maps]
    gone.unlink()
    with pytest.raises(HashError, match="hash"):
        hash_files(paths)
    assert list(scene.out.iterdir()) == []


def test_the_groups_table_is_long_format(scene: Scene) -> None:
    report = group_maps(scene.result.maps, scene.labels)
    dest = write_group_table(report, scene.out / "groups.csv")
    rows = read_csv(dest)
    assert rows[0] == ["group_kind", "group", "n", "view", "key", "mean", "median", "p25", "p75"]
    assert all(len(r) == 9 for r in rows)
    styled = [r for r in rows[1:] if r[:2] == ["type", "style"]]
    views = {r[3] for r in styled}
    assert views == {"cell", "block", "component", "extra"}
    cell = next(r for r in styled if r[3] == "cell" and r[4] == "b05_mlp")
    assert cell[2] == "1" and float(cell[5]) == pytest.approx(0.5)  # one unit: two epochs averaged
    assert next(r for r in styled if r[3] == "block" and r[4] == "block_01")[5] != ""
    assert [r[4] for r in styled if r[3] == "component"] == [
        "self_attn",
        "cross_attn",
        "mlp",
        "adaln",
    ]
    assert [r[4] for r in styled if r[3] == "extra"] == ["extra"]
    kinds = [r[0] for r in rows[1:]]
    assert kinds == sorted(kinds, key=["type", "format", "rank"].index)
    assert len(styled) == 112 + 28 + 4 + 1


def test_extra_cells_get_their_group_name_as_key() -> None:
    from tests.unit.blockmap_groups_helpers import EXTRA, MLP0, mk

    report = group_maps([mk("/r/a/x.safetensors", {MLP0: 1.0, EXTRA: 1.0})], None)
    keys = [r[4] for r in group_rows(report) if r[3] == "cell"]
    assert keys[-1] == "final_layer" and keys[0] == "b00_self_attn"
    assert CellKey.of_group("final_layer") in report.groups[0].cells


def test_the_skipped_table_has_path_reason_and_message(scene: Scene) -> None:
    dest = write_skipped_table(scene.result.skipped, scene.out / "skipped.csv")
    rows = read_csv(dest)
    assert rows[0] == ["path", "reason", "message"]
    assert rows[1][0] == str(scene.root / "plain" / "broken.safetensors")
    assert rows[1][1] == "unreadable" and rows[1][2]
    assert list(skipped_rows(())) == [["path", "reason", "message"]]


def test_the_info_file_records_how_the_run_was_made(scene: Scene) -> None:
    report = group_maps(scene.result.maps, scene.labels)
    document = info_document(
        scene.result,
        report,
        scene.labels,
        inputs=[scene.root],
        recursive=True,
        hashed=True,
        now=NOW,
    )
    dest = write_info(document, scene.out / "info.json")
    info = json.loads(dest.read_text(encoding="utf-8"))
    assert info["created_utc"] == "2026-05-01T12:30:45+00:00"
    assert info["app_version"] == anima_merger.__version__
    assert set(info["versions"]) == {"python", "torch", "numpy", "pydantic"}
    assert all(isinstance(v, str) and v for v in info["versions"].values())
    assert info["labels"] == {"path": str(scene.labels_path), "sha256": scene.labels.sha256}
    assert info["inputs"] == [str(scene.root)]
    assert info["hash_files"] is True
    assert info["recursive"] is True
    counts = info["counts"]
    assert counts["skipped_links"] == 0 and counts["ignored"] == 0
    assert counts["unreadable_folders"] == 0
    assert counts["mapped"] == 3 and counts["skipped"] == 1 and counts["null_maps"] == 0
    assert counts["skipped_by_reason"] == {"unreadable": 1}
    assert counts["units"] == 2
    assert counts["units_per_group"]["type:style"] == 1
    assert counts["units_per_group"]["type:unlabeled"] == 1
    assert list(info) == sorted(info)  # stable key order


def test_the_info_file_without_labels_or_hashes(scene: Scene) -> None:
    report = group_maps(scene.result.maps, None)
    document = info_document(
        scene.result, report, None, inputs=[scene.root], recursive=False, hashed=False, now=NOW
    )
    assert document["labels"] is None and document["hash_files"] is False
    assert document["recursive"] is False
    first = write_info(document, scene.out / "a.json")
    second = write_info(document, scene.out / "b.json")
    assert first.read_bytes() == second.read_bytes()


def test_the_info_file_can_be_plain_text(scene: Scene) -> None:
    document = info_document(
        scene.result, group_maps([], None), None, inputs=[], recursive=True, hashed=False, now=NOW
    )
    dest = write_info(document, scene.out / "info.txt", suffix=".txt")
    assert json.loads(dest.read_text(encoding="utf-8"))["counts"]["mapped"] == 3


def test_protected_files_are_the_loras_and_the_labels(scene: Scene) -> None:
    protected = set(protected_files(scene.result, scene.labels))
    assert scene.labels_path in protected
    assert scene.root / "plain" / "broken.safetensors" in protected
    assert {m.path for m in scene.result.maps} <= protected
    assert scene.labels_path not in set(protected_files(scene.result, None))


def test_the_labels_file_is_never_overwritten(scene: Scene) -> None:
    before = scene.labels_path.read_bytes()
    report = group_maps(scene.result.maps, scene.labels)
    protected = protected_files(scene.result, scene.labels)
    with pytest.raises(SafeWriteError, match="input"):
        write_group_table(report, scene.labels_path, overwrite=True, protected=protected)
    assert scene.labels_path.read_bytes() == before
    assert [p.name for p in scene.labels_path.parent.iterdir() if p.name.startswith(".")] == []


def test_a_lora_file_is_never_overwritten_by_the_tables(tmp_path: Path) -> None:
    from tests.unit.blockmap_groups_helpers import MLP0, mk

    victim = tmp_path / "x.csv"
    victim.write_text("model data")
    m = mk(str(victim), {MLP0: 1.0})
    with pytest.raises(SafeWriteError, match="input"):
        write_file_table([m], victim, labels=None, overwrite=True)
    assert victim.read_text() == "model data"
    with pytest.raises(SafeWriteError, match="input"):
        write_skipped_table([SkippedFile(victim, SkipReason.DAMAGED, "m")], victim, overwrite=True)
    assert victim.read_text() == "model data"


def test_nothing_is_left_behind_when_a_write_fails(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(SafeWriteError, match="space"):
        write_file_table(scene.result.maps, scene.out / "files.csv", labels=scene.labels)
    with pytest.raises(SafeWriteError, match="space"):
        write_info(
            info_document(
                scene.result, group_maps([], None), None, inputs=[], recursive=True, hashed=False
            ),
            scene.out / "i.json",
        )
    assert list(scene.out.iterdir()) == []


def test_an_existing_output_needs_overwrite(scene: Scene) -> None:
    dest = scene.out / "files.csv"
    write_file_table(scene.result.maps, dest, labels=None)
    with pytest.raises(SafeWriteError, match="already exists"):
        write_file_table(scene.result.maps, dest, labels=None)
    write_file_table(scene.result.maps, dest, labels=None, overwrite=True)


def test_labels_type_is_independent_of_the_note(scene: Scene) -> None:
    labels: LoraLabels = scene.labels
    report = group_maps(scene.result.maps, labels)
    assert {g.name for g in report.groups if g.kind == "type"} == {"style", "unlabeled"}
    assert "artist" not in {g.name for g in report.groups}


# --- names that are not valid UTF-8, and cells that could be formulas ---------------------


def _bad_name(folder: Path, stem: str = "bad") -> Path:
    path = folder / os.fsdecode(stem.encode() + b"\xff.safetensors")
    try:
        path.touch()
    except OSError:
        pytest.skip("this file system refuses names that are not valid UTF-8")
    path.unlink()
    return path


def _all_four_tables(scene: Scene) -> list[Path]:
    report = group_maps(scene.result.maps, scene.labels)
    paths = [
        write_file_table(scene.result.maps, scene.out / "files.csv", labels=scene.labels),
        write_group_table(report, scene.out / "groups.csv"),
        write_skipped_table(scene.result.skipped, scene.out / "skipped.csv"),
        write_info(
            info_document(
                scene.result,
                report,
                scene.labels,
                inputs=[scene.root],
                recursive=True,
                hashed=False,
            ),
            scene.out / "info.json",
        ),
    ]
    return paths


def test_a_name_that_is_not_utf8_is_escaped_in_maps_and_skipped(scene: Scene) -> None:
    write_const_lora(_bad_name(scene.root / "plain", "good"), {MLP: 0.5})
    write_raw(_bad_name(scene.root / "plain", "broken"), b"not safetensors at all")
    scene.result = block_map_paths([scene.root])
    for path in _all_four_tables(scene):
        path.read_bytes().decode("utf-8")  # parses as UTF-8
    files = read_csv(scene.out / "files.csv")
    skipped = read_csv(scene.out / "skipped.csv")
    assert any(r[0].endswith("good\\xff.safetensors") for r in files)
    assert any(r[0].endswith("broken\\xff.safetensors") for r in skipped)


def test_a_bad_name_in_the_inputs_is_escaped_in_the_info_file(scene: Scene) -> None:
    folder = scene.root / os.fsdecode(b"dir\xff")
    try:
        folder.mkdir()
    except OSError:
        pytest.skip("this file system refuses names that are not valid UTF-8")
    document = info_document(
        scene.result,
        group_maps(scene.result.maps, None),
        None,
        inputs=[folder],
        recursive=True,
        hashed=False,
    )
    path = write_info(document, scene.out / "info.json")
    inputs = json.loads(path.read_text(encoding="utf-8"))["inputs"]
    assert inputs[0].endswith("dir\\xff")


@pytest.mark.parametrize("first", ["=", "+", "-", "@"])
def test_a_note_that_could_be_a_formula_gets_a_leading_quote(tmp_path: Path, first: str) -> None:
    root = tmp_path / "loras"
    root.mkdir()
    write_const_lora(root / "a.safetensors", {MLP: 0.5})
    labels_path = tmp_path / "labels.csv"
    labels_path.write_text(f'path,type,note\n{root},style,"{first}1+2"\n', encoding="utf-8")
    labels = read_labels(labels_path)
    result = block_map_paths([root])
    rows = list(file_rows(result.maps, labels))
    assert rows[1][rows[0].index("note")] == f"'{first}1+2"
    assert labels.rows[0].note == f"{first}1+2"  # the labels themselves are unchanged


@pytest.mark.parametrize("first", ["\t", "\r"])
def test_a_note_starting_with_a_tab_or_cr_gets_a_leading_quote_too(
    tmp_path: Path, first: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the labels file refuses such a note (leading white space is stripped, control characters are
    # refused), so the cell is reached with a stand-in label: the table must not rely on that
    from types import SimpleNamespace

    from anima_merger.core.blockmap import csv_out

    root = tmp_path / "loras"
    root.mkdir()
    write_const_lora(root / "a.safetensors", {MLP: 0.5})
    monkeypatch.setattr(csv_out, "label_for", lambda labels, path: SimpleNamespace(
        type="style", note=f"{first}1+2"))  # fmt: skip
    result = block_map_paths([root])
    rows = list(file_rows(result.maps, object()))  # type: ignore[arg-type]
    assert rows[1][rows[0].index("note")] == f"'{first}1+2"


def test_a_normal_note_is_unchanged(tmp_path: Path) -> None:
    root = tmp_path / "loras"
    root.mkdir()
    write_const_lora(root / "a.safetensors", {MLP: 0.5})
    labels_path = tmp_path / "labels.csv"
    labels_path.write_text(f"path,type,note\n{root},style,artist - 2\n", encoding="utf-8")
    rows = list(file_rows(block_map_paths([root]).maps, read_labels(labels_path)))
    assert rows[1][rows[0].index("note")] == "artist - 2"
