"""The `anima-merger lora-resize` command, driven through main() on tiny synthetic LoRAs."""

import csv
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_lora_resize
from anima_merger.cli import main
from anima_merger.core.io import read_header
from anima_merger.core.jobs import ProgressFn
from anima_merger.core.lora_resize import check_lora_resize, resize_lora
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.core.safe_write import SafeWriteError
from tests.unit.cli_helpers import ClosedPipe
from tests.unit.conversion_helpers import names_in_dir
from tests.unit.lora_merge_helpers import assert_updates_close, dense_updates, make_lora
from tests.unit.lora_merge_helpers import module_ranks as ranks_in
from tests.unit.lora_resize_helpers import resize_request, sv_fro

COLUMNS = ["module", "part", "old_rank", "new_rank", "energy_kept"]


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["lora-resize", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def work(tmp_path: Path) -> Path:
    for name in ("in", "out"):
        (tmp_path / name).mkdir()
    return tmp_path


@pytest.fixture
def lora(work: Path) -> Path:
    return make_lora(work / "in", "a.safetensors", rank=6, seed=1)


@pytest.fixture
def dest(work: Path) -> Path:
    return work / "out" / "r.safetensors"


@pytest.fixture
def csv_dest(work: Path) -> Path:
    return work / "out" / "t.csv"


def read_csv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


# --- the result ----------------------------------------------------------------------------


def test_a_fixed_rank_lowers_every_module_and_the_recipe_is_readable(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, lora, "--out", dest, "--rank", "2")
    assert (code, err) == (0, "")
    assert set(ranks_in(dest).values()) == {2}
    recipe = read_any_recipe(read_header(dest))
    assert isinstance(recipe, LoraMergeRecipe)
    assert f"Written: {dest} (" in out
    assert "Ranks before: min 6, median 6, max 6" in out
    assert "Ranks after: min 2, median 2, max 2" in out
    assert "The recipe is saved inside the file: see it with 'anima-merger recipe FILE'." in out


def test_the_recipe_command_shows_the_rule_that_was_used(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        run(capsys, lora, "--out", dest, "--rank-method", "sv_fro", "--rank-param", "0.9")[0] == 0
    )
    assert main(["recipe", str(dest)]) == 0
    assert "sv_fro 0.9" in capsys.readouterr().out


def test_the_output_is_byte_identical_to_the_core_with_the_same_request(
    lora: Path, dest: Path, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, _ = run(capsys, lora, "--out", dest, "--rank-method", "sv_fro", "--rank-param",
                     "0.8", "--rank", "6")  # fmt: skip
    assert code == 0
    expected = work / "out" / "core.safetensors"
    resize_lora(resize_request(lora, sv_fro(0.8, 6)), expected, protected=[])
    assert dest.read_bytes() == expected.read_bytes()


def test_full_rank_gives_the_lora_back(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, lora, "--out", dest, "--rank", "6")
    assert code == 0 and "Energy kept: 100.0% overall" in out
    assert_updates_close(dense_updates(dest), dense_updates(lora))


def test_size_energy_and_the_five_weakest_modules_are_reported(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, lora, "--out", dest, "--rank", "1")
    assert (code, err) == (0, "")
    assert re.search(r"Size: .+ -> .+ \(\d+\.\d% of the original\)", out)
    assert "Energy kept: " in out and "% overall" in out
    after = out.split("Modules that keep the least energy:")[1].splitlines()[1:]
    listed = [line for line in after if line.startswith("  ") and "%" in line]
    assert len(listed) == 5
    shares = [float(line.rsplit(None, 1)[1].rstrip("%")) for line in listed]
    assert shares == sorted(shares)
    assert "warning: At rank 1," in out and "(certain" in out


def test_a_dynamic_rule_without_rank_takes_the_largest_rank_of_the_file_as_maximum(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, lora, "--out", dest, "--rank-method", "sv_fro", "--rank-param",
                       "0.5")  # fmt: skip
    assert code == 0
    assert "  Rule: sv_fro 0.5, at most 6 per module" in out
    assert "below" not in out
    ranks = set(ranks_in(dest).values())
    assert max(ranks) <= 6 and min(ranks) >= 1


def test_a_dynamic_rule_with_a_rank_uses_it_as_the_maximum(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, lora, "--out", dest, "--rank", "3", "--rank-method", "sv_fro",
                       "--rank-param", "1")  # fmt: skip
    assert code == 0 and "  Rule: sv_fro 1, at most 3 per module" in out
    assert set(ranks_in(dest).values()) == {3}


def test_a_rank_above_the_rank_of_the_modules_is_noted_once(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, lora, "--out", dest, "--rank", "10")
    assert code == 0 and max(ranks_in(dest).values()) == 6
    assert out.count("have a rank below the 10 asked for") == 1


def test_the_text_encoder_part_is_resized_with_the_same_rule_and_reported(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    te = make_lora(work / "in", "te.safetensors", rank=4, text_encoder=True)
    code, out, _ = run(capsys, te, "--out", dest, "--rank", "2")
    assert code == 0
    assert "Modules: 280 of the transformer, 196 of the text encoder" in out
    assert "Text encoder modules written: 196" in out and "da verificare su Anima" in out
    assert set(ranks_in(dest).values()) == {2}


def test_no_te_leaves_the_text_encoder_part_out(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    te = make_lora(work / "in", "te.safetensors", rank=4, text_encoder=True)
    code, out, _ = run(capsys, te, "--out", dest, "--rank", "2", "--no-te")
    assert code == 0 and "Modules: 280 of the transformer, 0 of the text encoder" in out
    assert "  Text encoder part: left out (--no-te)" in out


# --- what was understood -------------------------------------------------------------------


def test_the_echo_is_printed_before_the_work(
    lora: Path,
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before: list[str] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        before.append(capsys.readouterr().out)
        return resize_lora(*args, **kwargs)

    monkeypatch.setattr(cli_lora_resize, "resize_lora", spy)
    code, _, _ = run(capsys, lora, "--out", dest, "--rank-method", "sv_fro", "--rank-param",
                     "0.95", "--no-hash")  # fmt: skip
    assert code == 0
    (echo,) = before
    assert "LoRA resize: a.safetensors" in echo
    assert "  Generation: made for 28 blocks (a guess from its blocks; give --source-blocks" in echo
    assert "  Ranks of its modules: 6" in echo
    assert "  Rule: sv_fro 0.95, at most 6 per module" in echo
    assert "  Text encoder part: included" in echo
    assert "  Metadata: first" in echo and "  Format: kohya" in echo
    assert "  Precision: keep (the type the factors of the LoRA are stored in)" in echo
    assert "  Hash of the source: no (--no-hash)" in echo
    assert f"  Output: {dest}" in echo and "Written:" not in echo
    assert "Disk space: the resized LoRA needs at most about " in echo


def test_the_echo_shows_every_option_back_and_a_fixed_rule_in_words(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, lora, "--out", dest, "--rank", "4", "--source-blocks", "28",
                       "--metadata", "minimal", "--format", "peft", "--precision", "bf16",
                       "--no-te", "--check")  # fmt: skip
    assert code == 0
    assert "  Rule: fixed rank 4" in out and "(as you said)" in out
    assert "  Metadata: minimal" in out and "  Format: peft" in out
    assert "  Precision: bf16" in out and "  Hash of the source: yes" in out


def test_the_stamp_decides_the_generation_and_the_echo_says_so(
    work: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stamped = work / "in" / "stamped.safetensors"
    assert main(["remap", str(lora), "--out", str(stamped), "--blocks", "40"]) == 0
    capsys.readouterr()
    code, out, _ = run(capsys, stamped, "--out", work / "out" / "s.safetensors", "--rank", "2",
                       "--check")  # fmt: skip
    assert code == 0 and "(from the remap stamp of the file)" in out and "made for 40" in out


# --- check ---------------------------------------------------------------------------------


def test_check_scans_creates_no_lora_and_prints_the_exact_numbers(
    lora: Path,
    dest: Path,
    work: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scans: list[bool] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        scans.append(kwargs["scan"])
        return check_lora_resize(*args, **kwargs)

    monkeypatch.setattr(cli_lora_resize, "check_lora_resize", spy)
    code, out, err = run(capsys, lora, "--out", dest, "--rank-method", "sv_fro", "--rank-param",
                         "0.5", "--check")  # fmt: skip
    assert (code, err) == (0, "")
    assert scans == [False, True]  # the headers first, then the scan
    assert "Written:" not in out and "Energy kept: " in out and "Ranks after: " in out
    assert re.search(r"Check passed: 0 errors and \d warnings?\. Nothing was created\.", out)
    assert "Disk space: the resized LoRA needs about " in out
    assert names_in_dir(work / "out") == []


def test_a_real_run_checks_from_the_headers_only_and_resizes_once(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    scans: list[bool] = []
    resizes: list[int] = []

    def spy_check(*args: Any, **kwargs: Any) -> Any:
        scans.append(kwargs["scan"])
        return check_lora_resize(*args, **kwargs)

    def spy_resize(*args: Any, **kwargs: Any) -> Any:
        resizes.append(1)
        return resize_lora(*args, **kwargs)

    monkeypatch.setattr(cli_lora_resize, "check_lora_resize", spy_check)
    monkeypatch.setattr(cli_lora_resize, "resize_lora", spy_resize)
    assert (
        run(capsys, lora, "--out", dest, "--rank-method", "sv_fro", "--rank-param", "0.9")[0] == 0
    )
    assert scans == [False] and resizes == [1]


def test_check_with_a_destination_that_exists_fails_and_keeps_it(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    dest.write_bytes(b"mine")
    scans: list[bool] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        scans.append(kwargs["scan"])
        return check_lora_resize(*args, **kwargs)

    monkeypatch.setattr(cli_lora_resize, "check_lora_resize", spy)
    code, out, err = run(capsys, lora, "--out", dest, "--rank", "6", "--check")
    assert scans == [False]  # the factors were never read
    assert code == 1 and "already exists" in err
    assert "Check failed: 1 error and 0 warnings. The LoRA resize would not start." in out
    assert dest.read_bytes() == b"mine"


def test_check_prints_each_finding_once(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    te = make_lora(work / "in", "te.safetensors", rank=4, text_encoder=True)
    code, out, _ = run(capsys, te, "--out", dest, "--rank", "2", "--check")
    assert code == 0
    assert out.count("this LoRA has a text encoder part") == 1
    assert out.count("less than 90% of the energy") == 1


# --- the CSV -------------------------------------------------------------------------------


def test_check_with_csv_writes_one_row_per_module_and_no_lora(
    work: Path, dest: Path, csv_dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    te = make_lora(work / "in", "te.safetensors", rank=4, text_encoder=True)
    code, out, err = run(capsys, te, "--out", dest, "--rank", "2", "--check", "--csv", csv_dest)
    assert (code, err) == (0, "")
    assert not dest.exists()
    rows = read_csv(csv_dest)
    assert rows[0] == COLUMNS and len(rows) - 1 == 280 + 196
    assert {row[1] for row in rows[1:]} == {"dit", "te"}
    assert all(row[2] == "4" and row[3] == "2" for row in rows[1:])
    assert all(0.0 < float(row[4]) <= 1.0 for row in rows[1:])
    assert f"CSV written: {csv_dest} (" in out and "Written:" not in out
    assert "No LoRA was created" in out


def test_the_energy_is_rounded_to_six_digits_in_the_csv(
    lora: Path, dest: Path, csv_dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, _ = run(capsys, lora, "--out", dest, "--rank", "2", "--check", "--csv", csv_dest)
    assert code == 0
    for row in read_csv(csv_dest)[1:]:
        assert len(row[4].split(".")[1]) <= 6


def test_a_real_run_with_csv_writes_the_lora_then_the_csv(
    lora: Path, dest: Path, csv_dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, lora, "--out", dest, "--rank", "3", "--csv", csv_dest)
    assert code == 0 and dest.exists()
    rows = read_csv(csv_dest)
    assert rows[0] == COLUMNS and len(rows) - 1 == 280
    assert out.index(f"Written: {dest}") < out.index("CSV written:")


@pytest.mark.parametrize("check", [[], ["--check"]])
def test_a_csv_that_exists_is_refused_before_any_work(
    check: list[str],
    lora: Path,
    dest: Path,
    csv_dest: Path,
    work: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_dest.write_text("mine", encoding="utf-8")
    monkeypatch.setattr(cli_lora_resize, "read_header", lambda path: pytest.fail("work started"))
    code, out, err = run(capsys, lora, "--out", dest, "--rank", "2", "--csv", csv_dest, *check)
    assert code == 1 and out == "" and "already exists" in err
    assert csv_dest.read_text(encoding="utf-8") == "mine"
    assert names_in_dir(work / "out") == ["t.csv"]


def test_a_csv_that_does_not_end_in_csv_is_refused_before_any_work(
    lora: Path, dest: Path, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(
        capsys, lora, "--out", dest, "--rank", "2", "--csv", work / "out" / "t.txt"
    )
    assert code == 1 and out == "" and ".csv" in err
    assert names_in_dir(work / "out") == []


def test_a_csv_failure_after_the_lora_keeps_the_lora_and_says_so(
    lora: Path,
    dest: Path,
    csv_dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise SafeWriteError("disk went away")

    monkeypatch.setattr(cli_lora_resize, "write_csv", fail)
    code, out, err = run(capsys, lora, "--out", dest, "--rank", "2", "--csv", csv_dest)
    assert code == 1 and dest.exists() and not csv_dest.exists()
    assert f"Written: {dest}" in out
    assert "the CSV was not written: disk went away." in err
    assert f"The LoRA is kept and not touched ({dest})." in err
    assert "To get the table, run the same command again with --check --csv NEW.csv" in err


def test_a_csv_os_error_in_check_mode_is_exit_1(
    lora: Path,
    dest: Path,
    csv_dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli_lora_resize, "write_csv", fail)
    code, out, err = run(capsys, lora, "--out", dest, "--rank", "2", "--csv", csv_dest, "--check")
    assert code == 1 and "the CSV was not written" in err and "No space left" in err
    assert "kept and not touched" not in err and not dest.exists()
    assert "--check --csv NEW.csv" in err
    assert "Check passed: 0 errors and" in out and "the CSV could not be written" in out


# --- findings, space -----------------------------------------------------------------------


def test_an_energy_warning_is_printed_once_with_its_label(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(
        capsys, lora, "--out", dest, "--rank-method", "sv_fro", "--rank-param", "0.3"
    )
    assert code == 0
    assert out.count("less than 90% of the energy") == 1
    assert "da verificare su Anima" in out or "to verify on Anima" in out


def test_not_enough_disk_space_stops_a_real_run_before_anything_is_created(
    work: Path,
    lora: Path,
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10, 9, 1))
    code, out, err = run(capsys, lora, "--out", dest, "--rank", "2")
    assert code == 1 and "not enough free disk space in" in err
    assert "the LoRA resize was not started because of the errors above. Nothing was created" in err
    assert "Written:" not in out and names_in_dir(work / "out") == []


def test_check_with_not_enough_disk_space_fails(
    work: Path,
    lora: Path,
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10, 9, 1))
    code, out, err = run(capsys, lora, "--out", dest, "--rank", "6", "--check")
    assert code == 1 and "not enough free disk space" in err
    assert "Check failed: 1 error and 0 warnings. The LoRA resize would not start." in out
    assert names_in_dir(work / "out") == []


def test_a_destination_that_exists_is_refused_and_kept(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest.write_bytes(b"mine")
    code, out, err = run(capsys, lora, "--out", dest, "--rank", "2")
    assert code == 1 and "Nothing was created" in err and "Written:" not in out
    assert dest.read_bytes() == b"mine"


def test_a_destination_that_is_the_source_is_refused_and_the_source_is_untouched(
    work: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = lora.read_bytes()
    code, out, err = run(capsys, lora, "--out", lora, "--rank", "2")
    assert code == 1 and "error:" in err and "Written:" not in out
    assert lora.read_bytes() == before and names_in_dir(work / "in") == ["a.safetensors"]


# --- errors of the plan --------------------------------------------------------------------


def test_peft_with_a_text_encoder_part_says_to_add_no_te_or_choose_kohya(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    te = make_lora(work / "in", "te.safetensors", text_encoder=True)
    code, out, err = run(capsys, te, "--out", dest, "--rank", "1", "--format", "peft")
    assert code == 1 and "Written:" not in out
    assert "PEFT" in err and "Add --no-te" in err and "--format kohya" in err
    assert names_in_dir(work / "out") == []


def test_peft_without_the_text_encoder_part_works(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    te = make_lora(work / "in", "te.safetensors", text_encoder=True)
    code, _, _ = run(capsys, te, "--out", dest, "--rank", "1", "--format", "peft", "--no-te")
    assert code == 0 and set(ranks_in(dest).values()) == {1}


def test_a_checkpoint_given_as_a_lora_is_refused(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.bake_helpers import make_checkpoint

    ckpt = make_checkpoint(work / "in", "ckpt.safetensors")
    code, out, err = run(capsys, ckpt, "--out", dest, "--rank", "1")
    assert code == 1 and "error:" in err and out == ""
    assert names_in_dir(work / "out") == []


def test_a_missing_file_is_exit_1_with_what_to_do(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, work / "in" / "nope.safetensors", "--out", dest, "--rank", "1")
    assert code == 1 and "was not found" in err and "Check the path" in err


def test_a_control_character_in_a_name_is_escaped(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    odd = make_lora(work / "in", "bad\x1bname.safetensors")
    code, out, _ = run(capsys, odd, "--out", dest, "--rank", "1", "--check")
    assert code == 0 and "bad\\x1bname.safetensors" in out and "\x1b" not in out


# --- Ctrl+C, failures and the pipe ----------------------------------------------------------


def _interrupt(monkeypatch: pytest.MonkeyPatch, name: str, error: BaseException) -> None:
    real: Any = {"resize_lora": resize_lora, "check_lora_resize": check_lora_resize}[name]

    def interrupted(*args: Any, progress: ProgressFn | None = None, **kwargs: Any) -> Any:
        def fail(done: int, total: int) -> None:
            raise error

        return real(*args, progress=fail, **kwargs)

    monkeypatch.setattr(cli_lora_resize, name, interrupted)


def test_ctrl_c_during_the_resize_leaves_nothing_and_exits_130(
    work: Path,
    lora: Path,
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt(monkeypatch, "resize_lora", KeyboardInterrupt())
    code, out, err = run(capsys, lora, "--out", dest, "--rank", "2")
    assert code == 130 and "Written:" not in out
    assert "LoRA resize cancelled." in err and "Traceback" not in err
    assert names_in_dir(work / "out") == []


def test_ctrl_c_during_the_scan_of_a_check_leaves_nothing_and_exits_130(
    work: Path,
    lora: Path,
    dest: Path,
    csv_dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt(monkeypatch, "check_lora_resize", KeyboardInterrupt())
    code, _, err = run(capsys, lora, "--out", dest, "--rank", "2", "--check", "--csv", csv_dest)
    assert code == 130 and "LoRA resize cancelled." in err
    assert names_in_dir(work / "out") == []


def test_a_write_failure_is_exit_1_and_leaves_nothing(
    work: Path,
    lora: Path,
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt(monkeypatch, "resize_lora", OSError(28, "No space left on device"))
    code, _, err = run(capsys, lora, "--out", dest, "--rank", "2")
    assert code == 1 and "error:" in err
    assert names_in_dir(work / "out") == []


def test_a_closed_pipe_is_exit_141(lora: Path, dest: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdout", ClosedPipe(fail_on_write=True))
    assert main(["lora-resize", str(lora), "--out", str(dest), "--rank", "2"]) == 141


def test_the_progress_line_is_cleared_after_the_run_the_scan_and_a_failure(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cleared: list[bool] = []
    monkeypatch.setattr(cli_lora_resize, "clear_progress", lambda stream: cleared.append(True))
    assert run(capsys, lora, "--out", dest, "--rank", "2")[0] == 0
    assert cleared == [True]
    assert (
        run(capsys, lora, "--out", dest.with_name("c.safetensors"), "--rank", "2", "--check")[0]
        == 0
    )
    assert cleared == [True, True]
    _interrupt(monkeypatch, "resize_lora", KeyboardInterrupt())
    assert run(capsys, lora, "--out", dest.with_name("x.safetensors"), "--rank", "2")[0] == 130
    assert cleared == [True, True, True]


def test_the_progress_goes_to_stderr_in_megabytes_for_the_scan_and_the_resize(
    lora: Path, dest: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def fake(stream: Any, phase: str) -> ProgressFn:
        seen.append(phase)
        return lambda done, total: None

    monkeypatch.setattr(cli_lora_resize, "byte_progress", fake)
    assert run(capsys, lora, "--out", dest, "--rank", "2", "--check")[0] == 0
    assert run(capsys, lora, "--out", dest, "--rank", "2")[0] == 0
    assert seen == ["scan", "resize"]
