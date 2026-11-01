"""The `anima-merger blockmap` command, driven through main() on tiny synthetic LoRAs."""

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

from anima_merger import cli_blockmap as bm
from anima_merger.cli import main
from anima_merger.core.blockmap import BlockMapResult, HashError
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.jobs import ProgressFn
from anima_merger.core.safe_write import SafeWriteError
from tests.st_files import write_raw
from tests.synthetic import write_checkpoint
from tests.unit.blockmap_helpers import MLP, write_const_lora
from tests.unit.cli_helpers import ClosedPipe

OUTPUTS = ("files.csv", "groups.csv", "skipped.csv", "info.json")
ATTN1 = "blocks.1.self_attn.q_proj"


class Scene(NamedTuple):
    root: Path
    out: Path
    labels: Path


@pytest.fixture
def scene(tmp_path: Path) -> Scene:
    root = tmp_path / "loras"
    (root / "styled").mkdir(parents=True)
    (root / "plain" / "deep").mkdir(parents=True)
    write_const_lora(root / "styled" / "e1.safetensors", {MLP: 0.5})
    write_const_lora(root / "plain" / "a.safetensors", {ATTN1: 0.5})
    write_const_lora(root / "plain" / "deep" / "b.safetensors", {MLP: 0.5}, rank=8)
    out = tmp_path / "out"
    out.mkdir()
    labels = tmp_path / "labels.csv"
    labels.write_text(f"path,type,note\n{root / 'styled'},style,artist\n", encoding="utf-8")
    return Scene(root, out, labels)


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["blockmap", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _must_not_run(monkeypatch: pytest.MonkeyPatch, name: str = "block_map_paths") -> None:
    def fail(*_args: object, **_kw: object) -> None:
        raise AssertionError(f"{name} must not run")

    monkeypatch.setattr(bm, name, fail)


def _raiser(error: BaseException) -> object:
    def raise_it(*_args: object, **_kw: object) -> None:
        raise error

    return raise_it


# --- the run -----------------------------------------------------------------------------


def test_a_run_writes_the_four_files_and_prints_the_summary(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(capsys, scene.root, "--out", scene.out)
    assert code == 0 and err == ""
    assert sorted(p.name for p in scene.out.iterdir()) == sorted(OUTPUTS)
    assert out.startswith("3 LoRA mapped, 3 units, 0 skipped.")
    assert "kind" in out and "Reliability: probable." in out
    assert out.rstrip().endswith(f"Tables written to: {scene.out}")
    assert f"\n\nTables written to: {scene.out}" in out  # a section of its own


def test_without_out_nothing_is_written(scene: Scene, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run(capsys, scene.root)
    assert code == 0 and "3 LoRA mapped" in out
    assert "Tables written" not in out
    assert list(scene.out.iterdir()) == []


def test_labels_give_type_groups_and_without_them_everything_is_unlabeled(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = _run(capsys, scene.root, "--labels", scene.labels)
    types = [ln.split()[1] for ln in out.splitlines() if ln.startswith("type ")]
    assert types == ["style", "unlabeled"]
    _, out, _ = _run(capsys, scene.root)
    types = [ln.split()[1] for ln in out.splitlines() if ln.startswith("type ")]
    assert types == ["unlabeled"]


def test_the_file_table_records_the_labels(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(capsys, scene.root, "--labels", scene.labels, "--out", scene.out)
    rows = {Path(r["path"]).name: r for r in _read_csv(scene.out / "files.csv")}
    assert rows["e1.safetensors"]["type"] == "style" and rows["e1.safetensors"]["note"] == "artist"
    assert rows["a.safetensors"]["type"] == "unlabeled"


def test_hash_adds_the_sha256_column(scene: Scene, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, _ = _run(capsys, scene.root, "--out", scene.out, "--hash")
    assert code == 0
    rows = _read_csv(scene.out / "files.csv")
    first = Path(rows[0]["path"])
    assert rows[0]["sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert json.loads((scene.out / "info.json").read_text(encoding="utf-8"))["hash_files"] is True


def test_without_hash_there_is_no_sha256_column(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(capsys, scene.root, "--out", scene.out)
    rows = _read_csv(scene.out / "files.csv")
    assert "sha256" not in rows[0]
    info = json.loads((scene.out / "info.json").read_text(encoding="utf-8"))
    assert info["hash_files"] is False


def test_no_recursive_stays_in_the_folder_and_the_info_file_says_so(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(capsys, scene.root / "plain", "--no-recursive", "--out", scene.out)
    assert code == 0 and out.startswith("1 LoRA mapped")
    info = json.loads((scene.out / "info.json").read_text(encoding="utf-8"))
    assert info["recursive"] is False
    other = scene.out.parent / "out2"
    other.mkdir()
    _, out, _ = _run(capsys, scene.root / "plain", "--out", other)
    assert out.startswith("2 LoRA mapped")
    assert json.loads((other / "info.json").read_text(encoding="utf-8"))["recursive"] is True


def test_the_info_file_has_the_counts_of_what_the_scan_left_out(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    write_raw(scene.root / "old.ckpt", b"pickle")
    _run(capsys, scene.root, "--out", scene.out)
    counts = json.loads((scene.out / "info.json").read_text(encoding="utf-8"))["counts"]
    assert counts["ignored"] == 1
    assert counts["skipped_links"] == 0 and counts["unreadable_folders"] == 0


def test_skipped_files_null_maps_and_ignored_files_appear_in_the_summary(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    write_raw(scene.root / "plain" / "broken.safetensors", b"not safetensors")
    write_checkpoint(scene.root / "plain" / "ckpt.safetensors", blocks=28)
    write_const_lora(scene.root / "styled" / "null.safetensors", {})
    write_raw(scene.root / "old.pt", b"pickle")
    code, out, _ = _run(capsys, scene.root, "--out", scene.out)
    assert code == 0
    assert "Skipped files: 2" in out
    assert "broken.safetensors" in out and "ckpt.safetensors" in out
    assert "change nothing in the DiT" in out and "null.safetensors" in out
    assert "Ignored pickle files: 1" in out
    rows = _read_csv(scene.out / "skipped.csv")
    assert sorted(Path(r["path"]).name for r in rows) == ["broken.safetensors", "ckpt.safetensors"]


def test_unreadable_folders_are_visible(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    denied = scene.root / "denied"
    result = BlockMapResult((), (), (), (), (denied,))
    monkeypatch.setattr(bm, "block_map_paths", lambda *_a, **_k: result)
    code, out, _ = _run(capsys, scene.root)
    assert code == 0
    assert "Folders that could not be read: 1" in out and str(denied) in out


def test_hostile_names_never_reach_the_terminal(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "evil\x1b[31m\nfake line.safetensors"
    write_raw(scene.root / "plain" / name, b"not safetensors")
    code, out, err = _run(capsys, scene.root, "--out", scene.out)
    assert code == 0
    assert "\x1b" not in out + err
    assert "evil\\x1b[31m\\x0afake line.safetensors" in out


# --- no LoRA at all ----------------------------------------------------------------------


def test_zero_maps_still_write_the_tables_and_exit_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "models"
    models.mkdir()
    write_checkpoint(models / "ckpt.safetensors", blocks=28)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    code, out, _ = _run(capsys, models, "--out", out_dir)
    assert code == 0
    assert out.splitlines()[0] == "No LoRA could be mapped."
    assert "ckpt.safetensors" in out and "Reliability" not in out
    assert out.rstrip().endswith(f"Tables written to: {out_dir}")
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(OUTPUTS)
    assert len(_read_csv(out_dir / "files.csv")) == 0
    assert len(_read_csv(out_dir / "groups.csv")) == 0
    assert len(_read_csv(out_dir / "skipped.csv")) == 1
    assert json.loads((out_dir / "info.json").read_text(encoding="utf-8"))["counts"]["mapped"] == 0


def test_an_empty_folder_with_hash_works_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    code, out, _ = _run(capsys, empty, "--out", out_dir, "--hash")
    assert code == 0 and out.startswith("No LoRA could be mapped.")


# --- usage and destination errors --------------------------------------------------------


def test_hash_without_out_is_a_usage_error(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _must_not_run(monkeypatch)
    code, out, err = _run(capsys, scene.root, "--hash")
    assert code == 2 and out == ""
    assert "--hash" in err and "--out" in err and "usage:" in err


def test_blockmap_needs_at_least_one_path(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(capsys)
    assert code == 2 and "PATH" in err


def test_a_missing_out_folder_is_exit_1_and_is_not_created(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _must_not_run(monkeypatch)
    missing = scene.out / "nope"
    code, out, err = _run(capsys, scene.root, "--out", missing)
    assert code == 1 and out == ""
    assert err.startswith("anima-merger: error: ") and "Create" in err
    assert not missing.exists()


def test_an_out_that_is_a_file_is_exit_1(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _must_not_run(monkeypatch)
    not_a_folder = write_raw(scene.out / "file.txt", b"x")
    code, _, err = _run(capsys, scene.root, "--out", not_a_folder)
    assert code == 1 and "folder" in err


@pytest.mark.parametrize("name", OUTPUTS)
def test_an_existing_output_stops_the_run_before_any_work(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    _must_not_run(monkeypatch, "block_map_paths")
    _must_not_run(monkeypatch, "hash_files")
    (scene.out / name).write_text("keep me", encoding="utf-8")
    code, out, err = _run(capsys, scene.root, "--out", scene.out, "--hash")
    assert code == 1 and out == ""
    assert name in err and "another folder" in err
    assert (scene.out / name).read_text(encoding="utf-8") == "keep me"
    assert [p.name for p in scene.out.iterdir()] == [name]


def test_there_is_no_overwrite_option(scene: Scene, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(capsys, scene.root, "--out", scene.out, "--overwrite")
    assert code == 2 and "usage:" in err


def test_bad_labels_stop_before_the_scan(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _must_not_run(monkeypatch)
    bad = write_raw(scene.out.parent / "bad.csv", b"path,type\nrelative,style\n")
    code, out, err = _run(capsys, scene.root, "--labels", bad, "--out", scene.out)
    assert code == 1 and out == ""
    assert err.startswith("anima-merger: error: ") and "bad.csv" in err
    assert list(scene.out.iterdir()) == []


def test_a_missing_labels_file_is_exit_1(scene: Scene, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(capsys, scene.root, "--labels", scene.out / "none.csv")
    assert code == 1 and "none.csv" in err


def test_a_bad_input_path_is_exit_1_and_writes_nothing(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(capsys, scene.root / "missing", "--out", scene.out)
    assert code == 1 and out == ""
    assert err.startswith("anima-merger: error: ") and "does not exist" in err
    assert "Traceback" not in err
    assert list(scene.out.iterdir()) == []


def test_the_out_folder_may_be_the_one_with_the_loras(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, _ = _run(capsys, scene.root, "--out", scene.root)
    assert code == 0
    assert sorted(p.name for p in scene.root.glob("*.*")) == sorted(OUTPUTS)


# --- write order and failures ------------------------------------------------------------


def test_the_files_are_written_in_order_with_the_info_file_last(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []

    def recording(name: str, original: object) -> object:
        def wrapper(*args: object, **kwargs: object) -> Path:
            order.append(name)
            return original(*args, **kwargs)  # type: ignore[operator, no-any-return]

        return wrapper

    for name, label in (
        ("write_file_table", "files"),
        ("write_group_table", "groups"),
        ("write_skipped_table", "skipped"),
        ("write_info", "info"),
    ):
        monkeypatch.setattr(bm, name, recording(label, getattr(bm, name)))
    code, _, _ = _run(capsys, scene.root, "--out", scene.out)
    assert code == 0 and order == ["files", "groups", "skipped", "info"]


def test_a_failed_write_reports_what_was_already_written(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, "write_skipped_table", _raiser(SafeWriteError("disk full. Free space")))
    code, out, err = _run(capsys, scene.root, "--out", scene.out)
    assert code == 1 and out.startswith("3 LoRA mapped")  # the summary was already shown
    assert "Tables written" not in out
    assert "disk full" in err
    assert "files.csv" in err and "groups.csv" in err
    assert "stay on disk" in err and "info.json is missing" in err
    assert sorted(p.name for p in scene.out.iterdir()) == ["files.csv", "groups.csv"]


def test_a_failure_on_the_first_file_says_nothing_was_written(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, "write_file_table", _raiser(SafeWriteError("disk full. Free space")))
    code, _, err = _run(capsys, scene.root, "--out", scene.out)
    assert code == 1 and "disk full" in err
    assert "Already written" not in err and "stay on disk" not in err


def test_a_failed_hash_writes_nothing(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, "hash_files", _raiser(HashError("cannot read. Check the file")))
    code, out, err = _run(capsys, scene.root, "--out", scene.out, "--hash")
    assert code == 1 and out == ""
    assert "cannot read" in err and err.startswith("anima-merger: error: ")
    assert list(scene.out.iterdir()) == []


def test_unexpected_errors_are_not_swallowed(scene: Scene, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bm, "block_map_paths", _raiser(RuntimeError("bug")))
    with pytest.raises(RuntimeError, match="bug"):
        main(["blockmap", str(scene.root)])


def test_any_expected_failure_is_shown_as_a_message_with_exit_1(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, "block_map_paths", _raiser(AnimaMergerError("odd. Do this")))
    code, out, err = _run(capsys, scene.root, "--out", scene.out)
    assert code == 1 and out == ""
    assert err.startswith("anima-merger: error: odd. Do this")
    assert "Traceback" not in err and "Already written" not in err


def test_a_programming_error_still_propagates_from_blockmap(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, "block_map_paths", _raiser(KeyError("bug")))
    with pytest.raises(KeyError):
        main(["blockmap", str(scene.root)])


# --- Ctrl+C ------------------------------------------------------------------------------


def test_ctrl_c_while_mapping_says_no_file_was_written(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, "block_map_paths", _raiser(KeyboardInterrupt()))
    code, out, err = _run(capsys, scene.root, "--out", scene.out)
    assert code == 130 and out == ""
    assert "cancelled" in err and "no output file was written" in err
    assert "Traceback" not in err and list(scene.out.iterdir()) == []


def test_ctrl_c_without_out_is_a_plain_cancel(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, "block_map_paths", _raiser(KeyboardInterrupt()))
    code, _, err = _run(capsys, scene.root)
    assert code == 130 and err == "Block map cancelled.\n"


def test_ctrl_c_while_hashing_writes_nothing(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, "hash_files", _raiser(KeyboardInterrupt()))
    code, _, err = _run(capsys, scene.root, "--out", scene.out, "--hash")
    assert code == 130 and "no output file was written" in err
    assert list(scene.out.iterdir()) == []


def test_ctrl_c_while_writing_lists_the_files_already_written(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, "write_group_table", _raiser(KeyboardInterrupt()))
    code, _, err = _run(capsys, scene.root, "--out", scene.out)
    assert code == 130
    assert "files.csv" in err and "groups.csv" not in err
    assert "info.json is missing" in err and "Traceback" not in err


def test_ctrl_c_while_printing_the_summary_says_no_file_was_written(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, "summary_lines", _raiser(KeyboardInterrupt()))
    code, _, err = _run(capsys, scene.root, "--out", scene.out)
    assert code == 130 and "no output file was written" in err
    assert list(scene.out.iterdir()) == []


def test_ctrl_c_while_printing_the_last_line_says_the_set_is_complete(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bm, "tables_written_line", _raiser(KeyboardInterrupt()))
    code, _, err = _run(capsys, scene.root, "--out", scene.out)
    assert code == 130 and "all the output files" in err
    assert sorted(p.name for p in scene.out.iterdir()) == sorted(OUTPUTS)


# --- progress ----------------------------------------------------------------------------


def test_progress_shows_the_phase_on_a_terminal_only(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, out, err = _run(capsys, scene.root, "--out", scene.out, "--hash")
    assert err == ""
    other = scene.out.parent / "out2"
    other.mkdir()
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    _, out_tty, err_tty = _run(capsys, scene.root, "--out", other, "--hash")
    assert out_tty.replace(str(other), str(scene.out)) == out
    assert "\rmap 1/3" in err_tty and "\rmap 3/3" in err_tty
    assert "\rhash 1/3" in err_tty and "\rhash 3/3" in err_tty
    assert err_tty.endswith("\r\x1b[K")
    assert err_tty.count("\r\x1b[K") == 2  # one clear at the end of each phase


def test_the_progress_line_is_cleared_on_error_and_on_ctrl_c(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)

    def interrupted(*_args: object, progress: ProgressFn | None = None, **_kw: object) -> None:
        assert progress is not None
        progress(1, 3)
        raise KeyboardInterrupt

    monkeypatch.setattr(bm, "block_map_paths", interrupted)
    code, _, err = _run(capsys, scene.root)
    assert code == 130 and "\rmap 1/3\r\x1b[K" in err

    def failing(*_args: object, progress: ProgressFn | None = None, **_kw: object) -> None:
        assert progress is not None
        progress(2, 3)
        raise HashError("cannot read. Check the file")

    monkeypatch.undo()
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr(bm, "hash_files", failing)
    code, _, err = _run(capsys, scene.root, "--out", scene.out, "--hash")
    assert code == 1 and "\rhash 2/3\r\x1b[K" in err


# --- closed pipe -------------------------------------------------------------------------


@pytest.mark.parametrize("fail_on_write", [True, False])
def test_a_closed_output_pipe_ends_quietly_with_141(
    scene: Scene,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fail_on_write: bool,
) -> None:
    redirected: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "dup2", lambda src, dst: redirected.append((src, dst)))
    monkeypatch.setattr(sys, "stdout", ClosedPipe(fail_on_write=fail_on_write))
    code = main(["blockmap", str(scene.root), "--out", str(scene.out)])
    assert code == 141
    assert capsys.readouterr().err == ""
    assert len(redirected) == 1 and redirected[0][1] == 1
    assert sorted(p.name for p in scene.out.iterdir()) == sorted(OUTPUTS)  # the files are done


# --- help --------------------------------------------------------------------------------


def test_help_explains_the_command_the_options_and_the_exit_codes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["blockmap", "--help"])
    out = capsys.readouterr().out
    assert code == 0
    for word in (
        "--labels",
        "--out",
        "--hash",
        "--no-recursive",
        "probable",
        "exit codes",
        "130",
        "141",
        "files.csv",
        "info.json",
    ):
        assert word in out
    assert "--overwrite" not in out
    text = " ".join(out.split())
    assert "cannot be told apart from a 28-block one" in text
    assert "wrong block numbers" in text
    assert "Anima-2.9B or 3.8B, leave it out" in text
    assert "at least" in text


def test_the_top_level_help_lists_both_commands(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--help"])
    out = capsys.readouterr().out
    assert code == 0 and "inspect" in out and "blockmap" in out


# --- torch stays out of the light commands -----------------------------------------------


def _modules_after(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed argument list, no shell
        [sys.executable, "-I", "-c", code, *args], capture_output=True, text=True, check=False
    )


def test_importing_the_cli_does_not_load_torch() -> None:
    done = _modules_after("import sys, anima_merger.cli; sys.exit(int('torch' in sys.modules))")
    assert done.returncode == 0, done.stderr


def test_blockmap_help_does_not_load_torch() -> None:
    code = (
        "import sys; from anima_merger.cli import main; "
        "r = main(['blockmap', '--help']); sys.exit(r or int('torch' in sys.modules))"
    )
    done = _modules_after(code)
    assert done.returncode == 0, done.stderr
    assert "--hash" in done.stdout


def test_inspect_does_not_load_torch(tmp_path: Path) -> None:
    code = (
        "import sys; from anima_merger.cli import main; "
        "r = main(['inspect', sys.argv[1]]); sys.exit(r or int('torch' in sys.modules))"
    )
    done = _modules_after(code, str(tmp_path))
    assert done.returncode == 0, done.stderr


def test_the_summary_formatter_does_not_load_torch() -> None:
    done = _modules_after(
        "import sys, anima_merger.cli_blockmap_format; sys.exit(int('torch' in sys.modules))"
    )
    assert done.returncode == 0, done.stderr


# --- summary before the writes -----------------------------------------------------------


def test_the_summary_is_printed_before_the_tables_are_written(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def spy(*_args: object, **_kw: object) -> Path:
        seen.append(capsys.readouterr().out)
        return scene.out / "x"

    monkeypatch.setattr(bm, "write_file_table", spy)
    monkeypatch.setattr(bm, "write_group_table", spy)
    monkeypatch.setattr(bm, "write_skipped_table", spy)
    monkeypatch.setattr(bm, "write_info", spy)
    code, out, _ = _run(capsys, scene.root, "--out", scene.out)
    assert code == 0
    assert seen[0].startswith("3 LoRA mapped") and "Tables written" not in seen[0]
    assert out.strip() == f"Tables written to: {scene.out}"


def test_the_summary_is_flushed_before_the_writes(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    class Recorder:
        def write(self, text: str) -> int:
            return len(text)

        def flush(self) -> None:
            events.append("flush")

        def isatty(self) -> bool:
            return False

    def spy(*_args: object, **_kw: object) -> Path:
        events.append("write")
        return scene.out / "x"

    monkeypatch.setattr(sys, "stdout", Recorder())
    monkeypatch.setattr(bm, "write_file_table", spy)
    monkeypatch.setattr(bm, "write_group_table", spy)
    monkeypatch.setattr(bm, "write_skipped_table", spy)
    monkeypatch.setattr(bm, "write_info", spy)
    assert main(["blockmap", str(scene.root), "--out", str(scene.out)]) == 0
    assert events[0] == "flush" and events[1] == "write"


@pytest.mark.parametrize("fail_on_write", [True, False])
def test_a_closed_pipe_during_the_summary_still_writes_the_tables_and_exits_141(
    scene: Scene,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fail_on_write: bool,
) -> None:
    redirected: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "dup2", lambda src, dst: redirected.append((src, dst)))
    monkeypatch.setattr(sys, "stdout", ClosedPipe(fail_on_write=fail_on_write))
    code = main(["blockmap", str(scene.root), "--out", str(scene.out)])
    assert code == 141
    assert sorted(p.name for p in scene.out.iterdir()) == sorted(OUTPUTS)
    assert capsys.readouterr().err == ""
    assert len(redirected) == 1 and redirected[0][1] == 1


def test_a_closed_pipe_without_out_just_ends_with_141(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "dup2", lambda *_a: None)
    monkeypatch.setattr(sys, "stdout", ClosedPipe(fail_on_write=True))
    assert main(["blockmap", str(scene.root)]) == 141


def test_a_failed_write_after_a_closed_pipe_is_still_reported(
    scene: Scene, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "dup2", lambda *_a: None)
    monkeypatch.setattr(sys, "stdout", ClosedPipe(fail_on_write=True))
    monkeypatch.setattr(bm, "write_group_table", _raiser(SafeWriteError("disk full. Free space")))
    code = main(["blockmap", str(scene.root), "--out", str(scene.out)])
    assert code == 1 and "disk full" in capsys.readouterr().err


# --- names that are not valid UTF-8 --------------------------------------------------------


def test_a_lora_name_that_is_not_utf8_does_not_lose_the_run(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    good = scene.root / "plain" / os.fsdecode(b"good\xff.safetensors")
    broken = scene.root / "plain" / os.fsdecode(b"broken\xff.safetensors")
    try:
        write_const_lora(good, {MLP: 0.5})
        write_raw(broken, b"not safetensors at all")
    except OSError:
        pytest.skip("this file system refuses names that are not valid UTF-8")
    code, out, err = _run(capsys, scene.root, "--out", scene.out)
    assert code == 0 and err == ""
    assert sorted(p.name for p in scene.out.iterdir()) == sorted(OUTPUTS)
    for name in OUTPUTS:
        (scene.out / name).read_bytes().decode("utf-8")
    assert any(
        r["path"].endswith("good\\xff.safetensors") for r in _read_csv(scene.out / "files.csv")
    )
    assert any(
        r["path"].endswith("broken\\xff.safetensors") for r in _read_csv(scene.out / "skipped.csv")
    )
    assert "broken\\udcff.safetensors" in out  # on the terminal, through safe_text


# --- the labels line and the label counts ----------------------------------------------------


def test_the_labels_line_is_printed_only_with_labels(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = _run(capsys, scene.root, "--labels", scene.labels)
    assert "Labels: 1 LoRA labeled, 2 not labeled." in out
    assert "matched nothing" not in out
    _, out, _ = _run(capsys, scene.root)
    assert "Labels:" not in out


def test_labels_that_match_nothing_are_reported_without_changing_the_exit_code(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    wrong = scene.out.parent / "wrong.csv"
    wrong.write_text(f"path,type,note\n/nowhere/at/all,style,\n{scene.root}x,other,\n", "utf-8")
    code, out, _ = _run(capsys, scene.root, "--labels", wrong, "--out", scene.out)
    assert code == 0
    assert "Labels: 0 LoRA labeled, 3 not labeled, 2 rows of the labels file matched nothing" in out
    assert "No LoRA got a label" in out and "/nowhere/at/all" in out
    info = json.loads((scene.out / "info.json").read_text(encoding="utf-8"))
    counts = info["counts"]
    assert (counts["labeled_files"], counts["unlabeled_files"], counts["unused_label_rows"]) == (
        0,
        3,
        2,
    )


def test_label_counts_in_the_info_file(scene: Scene, capsys: pytest.CaptureFixture[str]) -> None:
    _run(capsys, scene.root, "--labels", scene.labels, "--out", scene.out)
    counts = json.loads((scene.out / "info.json").read_text(encoding="utf-8"))["counts"]
    assert (counts["labeled_files"], counts["unlabeled_files"], counts["unused_label_rows"]) == (
        1,
        2,
        0,
    )


def test_label_counts_are_null_without_labels(
    scene: Scene, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(capsys, scene.root, "--out", scene.out)
    info = json.loads((scene.out / "info.json").read_text(encoding="utf-8"))
    assert info["counts"]["labeled_files"] is None
    assert info["counts"]["unlabeled_files"] is None
    assert info["counts"]["unused_label_rows"] is None
    assert info["inputs"] == [str(scene.root)] and "input_folders" not in info
