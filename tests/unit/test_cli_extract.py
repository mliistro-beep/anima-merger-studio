"""The `anima-merger extract` command, driven through main() on tiny synthetic checkpoints."""

import csv
import re
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_extract, cli_op_report
from anima_merger.cli import main
from anima_merger.core.io import read_header
from anima_merger.core.lora_extract import check_lora_extract, extract_lora
from anima_merger.core.lora_rank_rules import RankMethod
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
from anima_merger.core.safe_write import SafeWriteError
from tests.unit.conversion_helpers import names_in_dir
from tests.unit.lora_extract_helpers import (
    extract,
    full_rank,
    make_base,
    pair,
    retype_copy,
    rule,
)
from tests.unit.lora_merge_helpers import module_ranks as ranks_in

COLUMNS = ["module", "group", "block", "rank", "energy_kept", "relative_change"]


def some_identical(key: str, shape: tuple[int, ...], index: int) -> Any:
    return None if index % 4 == 0 else full_rank(shape, seed=100 + index)


@pytest.fixture
def work(tmp_path: Path) -> Path:
    for name in ("in", "out"):
        (tmp_path / name).mkdir()
    return tmp_path


@pytest.fixture
def files(work: Path) -> tuple[Path, Path]:
    return pair(work / "in", delta=some_identical)


@pytest.fixture
def dest(work: Path) -> Path:
    return work / "out" / "x.safetensors"


@pytest.fixture
def csv_dest(work: Path) -> Path:
    return work / "out" / "t.csv"


def run(
    capsys: pytest.CaptureFixture[str], files: tuple[Path, Path], *argv: str | Path
) -> tuple[int, str, str]:
    base, tuned = files
    code = main(["extract", "--base", str(base), "--tuned", str(tuned), *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def read_csv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def no_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any read of weights fail the test."""

    def fail(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("a weight was read")

    monkeypatch.setattr("anima_merger.core.lora_extract.measure_modules", fail)
    monkeypatch.setattr("anima_merger.core.lora_extract.hash_files", fail)


# --- the result ----------------------------------------------------------------------------


def test_a_fixed_rank_extraction_writes_the_lora_and_the_recipe_is_readable(
    files: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, files, "--out", dest, "--rank", "2")
    assert (code, err) == (0, "")
    assert dest.exists()
    assert set(ranks_in(dest, 28).values()) == {2} and len(ranks_in(dest, 28)) == 210
    recipe = read_any_recipe(read_header(dest))
    assert isinstance(recipe, LoraExtractRecipe) and recipe.energy_kept is None
    assert f"Written: {dest} (" in out
    assert "Modules: 210 extracted of 280 candidates; 70 identical in the two checkpoints" in out
    assert "Ranks: min 2, median 2, max 2" in out
    assert "the recipe does not record the energy" in out
    assert "The recipe is saved inside the file: see it with 'anima-merger recipe FILE'." in out
    assert main(["recipe", str(dest)]) == 0
    assert "sha256" in capsys.readouterr().out


def test_the_default_rank_is_32_and_a_rank_above_the_module_size_is_capped(
    files: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, files, "--out", dest, "--no-hash")
    assert code == 0 and "  Rule: fixed rank 32" in out
    assert dest.exists() and max(ranks_in(dest, 28).values()) <= 32


def test_the_output_is_byte_identical_to_the_core_with_the_same_request(
    files: tuple[Path, Path], dest: Path, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, _ = run(capsys, files, "--out", dest, "--rank", "3", "--rank-method", "sv_fro",
                     "--rank-param", "0.8", "--no-hash")  # fmt: skip
    assert code == 0
    expected = work / "out" / "core.safetensors"
    extract(work / "out", *files, rule(RankMethod.SV_FRO, 0.8, 3), name="core.safetensors",
            hash_sources=False)  # fmt: skip
    assert dest.exists() and dest.read_bytes() == expected.read_bytes()


def test_a_dynamic_rule_records_the_energy_and_the_result_says_so(
    files: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, files, "--out", dest, "--rank-method", "sv_ratio",
                       "--rank-param", "2", "--rank", "8", "--no-hash")  # fmt: skip
    assert code == 0 and "  Rule: sv_ratio 2, at most 8 per module" in out
    recipe = read_any_recipe(read_header(dest))
    assert isinstance(recipe, LoraExtractRecipe) and recipe.energy_kept is not None
    assert "It is recorded in the recipe." in out


def test_energy_weakest_modules_and_changed_blocks_are_reported(
    files: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, files, "--out", dest, "--rank", "1", "--no-hash")
    assert (code, err) == (0, "")
    assert "Energy kept: " in out and "% overall" in out
    listed = out.split("Modules that keep the least energy:")[1].splitlines()[1:6]
    assert len(listed) == 5 and all("%" in line for line in listed)
    assert len(re.findall(r"^  block \d+  \d+\.\d\d%$", out, re.MULTILINE)) == 10


def test_include_adds_the_adaln_modules(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    both = pair(work / "in", modules="with_adaln")
    code, out, _ = run(capsys, both, "--out", dest, "--rank", "2", "--include", "adaln",
                       "--no-hash")  # fmt: skip
    assert code == 0 and "  Groups: attention and MLP, adaLN" in out
    assert "Modules: 448 extracted of 448 candidates" in out


def test_peft_format_and_a_precision_are_applied(
    files: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, files, "--out", dest, "--rank", "2", "--format", "peft",
                       "--precision", "bf16", "--no-hash")  # fmt: skip
    assert code == 0 and "  Format: peft" in out and "  Precision: bf16 (as you said)" in out
    assert dest.exists()
    dtypes = {info.dtype for info in read_header(dest).tensors.values()}
    assert dtypes == {"BF16"}


# --- what was understood -------------------------------------------------------------------


def test_the_echo_is_printed_before_the_work(
    files: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before: list[str] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        before.append(capsys.readouterr().out)
        return extract_lora(*args, **kwargs)

    monkeypatch.setattr(cli_extract, "extract_lora", spy)
    code, _, _ = run(capsys, files, "--out", dest, "--rank", "2", "--no-hash")
    assert code == 0
    assert len(before) == 1
    echo = before[0]
    assert "Base (A): base.safetensors  28 blocks, prefix net., no variant" in echo
    assert "Tuned (B): tuned.safetensors" in echo
    assert "  Precision: fp32 (the widest stored type of the tuned model)" in echo
    assert "  Hash of the checkpoints: no (--no-hash)" in echo
    assert f"  Output: {dest}" in echo and "Written:" not in echo
    assert "about 2 minutes on CPU for two 4 GB checkpoints at rank 32, hashes included" in echo
    assert "(probabile)" in echo
    assert "Disk space: the LoRA needs at most about " in echo


# --- check ---------------------------------------------------------------------------------


def test_check_reads_headers_only_creates_nothing_and_prints_the_candidates(
    files: tuple[Path, Path],
    dest: Path,
    work: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_weights(monkeypatch)
    scans: list[bool] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        scans.append(kwargs["scan"])
        return check_lora_extract(*args, **kwargs)

    monkeypatch.setattr(cli_extract, "check_lora_extract", spy)
    before = names_in_dir(work / "out")
    code, out, err = run(capsys, files, "--out", dest, "--rank", "4", "--check")
    assert (code, err) == (0, "")
    assert scans == [False]
    assert "Candidate modules: 280" in out and "Size of the LoRA: at most about " in out
    assert "Disk space: the LoRA needs at most about " in out
    assert "No weight was read" in out and "Written:" not in out
    assert re.search(r"Check passed: 0 errors and \d warnings?\. Nothing was created\.", out)
    assert names_in_dir(work / "out") == before == []


def test_a_real_run_checks_from_the_headers_only_and_extracts_once(
    files: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scans: list[bool] = []
    runs: list[int] = []

    def spy_check(*args: Any, **kwargs: Any) -> Any:
        scans.append(kwargs["scan"])
        return check_lora_extract(*args, **kwargs)

    def spy_run(*args: Any, **kwargs: Any) -> Any:
        runs.append(1)
        return extract_lora(*args, **kwargs)

    monkeypatch.setattr(cli_extract, "check_lora_extract", spy_check)
    monkeypatch.setattr(cli_extract, "extract_lora", spy_run)
    assert run(capsys, files, "--out", dest, "--rank", "2", "--no-hash")[0] == 0
    assert scans == [False] and runs == [1]


def test_check_with_a_destination_that_exists_fails_before_any_weight_and_keeps_it(
    files: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_weights(monkeypatch)
    dest.write_bytes(b"mine")
    code, out, err = run(capsys, files, "--out", dest, "--check")
    assert code == 1 and "already exists" in err
    assert "Check failed: 1 error and 0 warnings. The extraction would not start." in out
    assert dest.read_bytes() == b"mine"


def test_a_real_run_with_a_destination_that_exists_is_exit_1_and_nothing_is_read(
    files: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_weights(monkeypatch)
    dest.write_bytes(b"mine")
    code, out, err = run(capsys, files, "--out", dest)
    assert code == 1 and "already exists" in err
    assert "the extraction was not started because of the errors above" in err
    assert dest.read_bytes() == b"mine"


# --- errors at the level of the headers ------------------------------------------------------


def test_the_same_file_twice_is_exit_1_and_nothing_is_read(
    files: tuple[Path, Path],
    dest: Path,
    work: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_weights(monkeypatch)
    base, _ = files
    code, out, err = run(capsys, (base, base), "--out", dest)
    assert code == 1 and "are the same file" in err
    assert names_in_dir(work / "out") == []


def test_checkpoints_of_different_generations_are_exit_1_with_the_advice(
    work: Path, files: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = make_base(work / "out", "other.safetensors", blocks=40)
    code, out, err = run(capsys, (files[0], other), "--out", dest)
    assert code == 1 and "same generation" in err and "blocks" in err
    assert not dest.exists()


def test_a_missing_file_is_exit_1_with_what_to_do(
    files: tuple[Path, Path], work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, (files[0], work / "nope.safetensors"), "--out", dest)
    assert code == 1 and "was not found" in err and not dest.exists()


def test_a_lora_given_as_a_checkpoint_is_refused(
    work: Path, files: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.lora_merge_helpers import make_lora

    lora = make_lora(work / "in", "l.safetensors", rank=4)
    code, out, err = run(capsys, (files[0], lora), "--out", dest)
    assert code == 1 and err and not dest.exists()


# --- disk, cancel --------------------------------------------------------------------------


def test_a_full_disk_stops_the_run_before_any_work(
    files: tuple[Path, Path],
    dest: Path,
    work: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_weights(monkeypatch)
    monkeypatch.setattr(cli_op_report, "free_space", lambda folder: (0, 10))
    code, out, err = run(capsys, files, "--out", dest, "--rank", "2")
    assert code == 1 and "not enough free disk space" in err and "Free some space" in err
    assert "Disk space: the LoRA needs at most about " in out and "10 B free" in out
    assert "was not started because of the errors above" in err
    assert names_in_dir(work / "out") == []


def test_check_with_a_full_disk_says_the_check_failed(
    files: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_op_report, "free_space", lambda folder: (0, 10))
    code, out, err = run(capsys, files, "--out", dest, "--check")
    assert code == 1 and "not enough free disk space" in err
    assert "Check failed: 1 error and 0 warnings." in out


def test_ctrl_c_during_the_work_is_exit_130_and_leaves_nothing(
    files: tuple[Path, Path],
    dest: Path,
    work: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}

    def stop_soon() -> bool:
        calls["count"] += 1
        return calls["count"] > 20

    def cancelling(*args: Any, **kwargs: Any) -> Any:
        return extract_lora(*args, **{**kwargs, "cancel": stop_soon})

    monkeypatch.setattr(cli_extract, "extract_lora", cancelling)
    code, out, err = run(capsys, files, "--out", dest, "--rank", "2", "--no-hash")
    assert code == 130 and "LoRA extraction cancelled." in err
    assert calls["count"] > 20 and names_in_dir(work / "out") == []


def test_a_keyboard_interrupt_is_exit_130(
    files: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_extract, "extract_lora", interrupted)
    code, _, err = run(capsys, files, "--out", dest, "--rank", "2")
    assert code == 130 and "LoRA extraction cancelled." in err


# --- findings, printed once ------------------------------------------------------------------


def test_the_identical_note_and_the_energy_warning_are_printed_once(
    files: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, files, "--out", dest, "--rank", "1", "--no-hash")
    assert code == 0
    assert out.count("70 of 280 modules are identical") == 1
    assert out.count("less than 90% of the energy") == 1
    assert "warning: 70 of 280 modules are identical" in out


def test_a_finding_of_the_headers_is_printed_once_with_its_label(
    work: Path, files: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, tuned = files
    mixed = retype_copy(tuned, work / "in" / "mixed.safetensors",
                        {"blocks.0.self_attn.q_proj.weight": "BF16"})  # fmt: skip
    code, out, _ = run(capsys, (base, mixed), "--out", dest, "--rank", "2", "--no-hash")
    assert code == 0
    assert out.count("stored in several types") == 1
    assert "(reliability: " in out


# --- the CSV -------------------------------------------------------------------------------


def test_a_real_run_with_csv_writes_the_lora_then_the_table(
    files: tuple[Path, Path], dest: Path, csv_dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, files, "--out", dest, "--rank", "3", "--csv", csv_dest,
                         "--no-hash")  # fmt: skip
    assert (code, err) == (0, "")
    assert csv_dest.exists()
    rows = read_csv(csv_dest)
    assert rows[0] == COLUMNS and len(rows) - 1 == 210
    assert {row[1] for row in rows[1:]} == {"attn_mlp"} and all(row[3] == "3" for row in rows[1:])
    assert all(0.0 < float(row[4]) <= 1.0 and float(row[5]) > 0.0 for row in rows[1:])
    assert all(row[2].isdigit() for row in rows[1:])
    assert out.index(f"Written: {dest}") < out.index(f"CSV written: {csv_dest}")


def test_a_csv_that_exists_is_refused_before_any_work(
    files: tuple[Path, Path],
    dest: Path,
    csv_dest: Path,
    work: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_dest.write_text("mine", encoding="utf-8")
    monkeypatch.setattr(cli_extract, "read_header", lambda path: pytest.fail("work started"))
    code, out, err = run(capsys, files, "--out", dest, "--csv", csv_dest)
    assert code == 1 and out == "" and "already exists" in err
    assert csv_dest.read_text(encoding="utf-8") == "mine"
    assert names_in_dir(work / "out") == ["t.csv"]


def test_a_csv_that_does_not_end_in_csv_is_refused_before_any_work(
    files: tuple[Path, Path], dest: Path, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, files, "--out", dest, "--csv", work / "out" / "t.txt")
    assert code == 1 and out == "" and ".csv" in err
    assert names_in_dir(work / "out") == []


def test_a_csv_failure_after_the_lora_keeps_the_lora_and_says_so(
    files: tuple[Path, Path],
    dest: Path,
    csv_dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise SafeWriteError("disk went away")

    monkeypatch.setattr(cli_extract, "write_csv", fail)
    code, out, err = run(capsys, files, "--out", dest, "--rank", "2", "--csv", csv_dest,
                         "--no-hash")  # fmt: skip
    assert code == 1 and dest.exists() and not csv_dest.exists()
    assert f"Written: {dest}" in out
    assert "the CSV was not written: disk went away." in err
    assert f"The LoRA is kept and not touched ({dest})." in err
    assert err.rstrip().endswith(
        "Fix the cause (free space, folder permissions), then run extract again with a new "
        "--out name and --csv NEW.csv; the extraction runs again from the start (about 2 "
        "minutes for two 4 GB checkpoints on CPU)"
    )


def test_a_csv_os_error_after_the_lora_is_exit_1(
    files: tuple[Path, Path],
    dest: Path,
    csv_dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli_extract, "write_csv", fail)
    code, _, err = run(capsys, files, "--out", dest, "--rank", "2", "--csv", csv_dest,
                       "--no-hash")  # fmt: skip
    assert code == 1 and "the CSV was not written" in err and "No space left" in err


def test_a_dynamic_rule_without_rank_says_the_maximum_is_the_default(
    files: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, files, "--out", dest, "--rank-method", "sv_fro",
                       "--rank-param", "0.9", "--check")  # fmt: skip
    assert code == 0
    assert (
        "  Rule: sv_fro 0.9, at most 32 per module (the default; raise it with --rank, for "
        "example --rank 128)"
    ) in out


@pytest.mark.parametrize(
    "extra",
    [
        ["--rank", "32", "--rank-method", "sv_fro", "--rank-param", "0.9"],
        ["--rank", "16"],
        [],
    ],
)
def test_the_default_note_is_not_added_when_the_rank_was_given_or_the_rule_is_fixed(
    extra: list[str], files: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, files, "--out", dest, "--check", *extra)
    assert code == 0 and "  Rule: " in out and "the default; raise it" not in out


def test_a_csv_equal_to_the_output_or_to_a_source_is_refused_before_any_work(
    files: tuple[Path, Path],
    dest: Path,
    work: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_weights(monkeypatch)
    before = names_in_dir(work / "in")
    code, out, err = run(capsys, files, "--out", dest, "--csv", dest)
    assert code == 1 and out == "" and ".csv" in err
    code, out, err = run(capsys, files, "--out", dest, "--csv", files[0])
    assert code == 1 and out == "" and err
    assert names_in_dir(work / "out") == [] and names_in_dir(work / "in") == before
