"""The `anima-merger lora-merge` command, driven through main() on tiny synthetic LoRAs."""

import shutil
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_lora_merge
from anima_merger.cli import main
from anima_merger.core.io import read_header
from anima_merger.core.jobs import ProgressFn
from anima_merger.core.lora_merge import merge_loras
from anima_merger.core.lora_merge_prepare import prepare_merge
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from tests.unit.cli_helpers import ClosedPipe
from tests.unit.conversion_helpers import names_in_dir
from tests.unit.lora_merge_helpers import (
    assert_updates_close,
    dense_updates,
    entry,
    expected_sum,
    make_lora,
    module_ranks,
    request_for,
)


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["lora-merge", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def work(tmp_path: Path) -> Path:
    for name in ("in", "out"):
        (tmp_path / name).mkdir()
    return tmp_path


@pytest.fixture
def a(work: Path) -> Path:
    return make_lora(work / "in", "a.safetensors", rank=2, seed=1)


@pytest.fixture
def b(work: Path) -> Path:
    return make_lora(work / "in", "b.safetensors", rank=3, seed=2)


@pytest.fixture
def dest(work: Path) -> Path:
    return work / "out" / "m.safetensors"


# --- the result ----------------------------------------------------------------------------


def test_concat_writes_the_weighted_sum_and_the_recipe_is_readable(
    a: Path, b: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(
        capsys, "--out", dest, "--lora", a, "--strength", "0.4", "--lora", b, "--strength", "-0.5"
    )
    assert (code, err) == (0, "")
    assert_updates_close(dense_updates(dest), expected_sum([(a, 0.4), (b, -0.5)]))
    assert set(module_ranks(dest).values()) == {5}
    recipe = read_any_recipe(read_header(dest))
    assert isinstance(recipe, LoraMergeRecipe) and recipe.mode == "concat"
    assert f"Written: {dest} (" in out
    assert "Rank of every module: 5" in out
    assert "The recipe is saved inside the file: see it with 'anima-merger recipe FILE'." in out


def test_the_recipe_command_prints_what_lora_merge_wrote(
    a: Path, b: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(capsys, "--out", dest, "--lora", a, "--lora", b)[0] == 0
    assert main(["recipe", str(dest)]) == 0
    shown = capsys.readouterr().out
    assert "a.safetensors" in shown and "b.safetensors" in shown


def test_the_output_is_byte_identical_to_the_core_with_the_same_request(
    a: Path, b: Path, dest: Path, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, _ = run(capsys, "--out", dest, "--lora", a, "--strength", "0.8", "--lora", b)
    assert code == 0
    expected = work / "out" / "core.safetensors"
    merge_loras(request_for([entry(a, 0.8), entry(b, 1.0)]), expected, protected=[])
    assert dest.read_bytes() == expected.read_bytes()


def test_the_summary_counts_the_modules_and_the_ranks(
    work: Path, b: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mixed = make_lora(work / "in", "mixed.safetensors", rank=4, text_encoder=True)
    code, out, _ = run(capsys, "--out", dest, "--lora", b, "--lora", mixed)
    assert code == 0
    assert "Modules: 280 of the transformer, 196 of the text encoder" in out
    assert "Text encoder modules written: 196" in out and "da verificare su Anima" in out
    assert "Ranks of the modules: 4 to 7" in out


def test_left_out_modules_are_counted_as_lora_modules_with_their_total(
    a: Path, b: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, "--out", dest, "--lora", a, "--weights", "blocks.0-13=0",
                       "--lora", b)  # fmt: skip
    assert code == 0
    assert "LoRA modules left out: 140 of 560 (weight 0 or alpha 0)" in out
    assert "Modules not merged" not in out


def test_modules_the_weights_say_to_copy_are_counted_apart(work: Path, a: Path) -> None:
    from dataclasses import replace

    from anima_merger.cli_lora_merge_format import result_lines
    from tests.unit.lora_merge_helpers import merge

    result, _ = merge(work / "out", [entry(a)])
    stats = replace(result.stats, skipped_weight_zero=0, skipped_copy_weights=3)
    lines = result_lines(replace(result, stats=stats), None, 280, warned=False)
    assert "LoRA modules left out: 3 of 280 (the weights say to copy the tensor)." in lines
    assert not [line for line in lines if "weight 0 or alpha 0" in line]


def test_the_weighted_request_is_recognized_once_and_reused_for_the_echo(
    a: Path, dest: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = prepare_merge

    def counting(request: Any) -> Any:
        calls.append(len(request.loras))
        return real(request)

    monkeypatch.setattr(cli_lora_merge, "prepare_merge", counting)
    assert run(capsys, "--out", dest, "--lora", a, "--check")[0] == 0
    assert calls == [1, 1]  # the weightless request, then the weighted one used for the echo


def test_the_echo_is_printed_before_an_error_of_the_core_check(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    big = make_lora(work / "in", "big.safetensors", rank=2049)
    code, out, err = run(capsys, "--out", dest, "--lora", big, "--lora", big)
    assert code == 1 and out.startswith("LoRA merge: 2 LoRAs (28 blocks)")
    assert "Written:" not in out and "svd mode with a smaller rank" in err


def test_the_late_warnings_are_not_printed_twice(
    work: Path, b: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    te = make_lora(work / "in", "te.safetensors", text_encoder=True)
    code, out, _ = run(capsys, "--out", dest, "--lora", te, "--lora", b)
    assert code == 0
    assert out.count("this LoRA has a text encoder part (196 modules") == 1
    assert "(reliability: da verificare su Anima)" in out


# --- svd -----------------------------------------------------------------------------------


def test_svd_prints_the_energy_and_the_five_weakest_modules(
    a: Path, b: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, "--out", dest, "--lora", a, "--lora", b, "--mode", "svd",
                         "--rank", "1")  # fmt: skip
    assert (code, err) == (0, "")
    assert "Mode: svd at rank 1" in out
    assert "Energy kept: " in out and "% overall" in out
    after = out.split("Modules that keep the least energy:")[1].splitlines()[1:]
    listed = [line for line in after if line.startswith("  ") and "%" in line]
    assert len(listed) == 5
    shares = [float(line.rsplit(None, 1)[1].rstrip("%")) for line in listed]
    assert shares == sorted(shares)
    assert "warning: At rank 1," in out
    assert set(module_ranks(dest).values()) == {1}


def test_svd_at_full_rank_keeps_everything_and_has_no_energy_warning(
    a: Path, b: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, "--out", dest, "--lora", a, "--lora", b, "--mode", "svd",
                       "--rank", "5")  # fmt: skip
    assert code == 0 and "Energy kept: 100.0% overall" in out and "At rank" not in out


def test_concat_prints_no_energy_lines(
    a: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, "--out", dest, "--lora", a)
    assert code == 0 and "Energy kept" not in out and "least energy" not in out


# --- what was understood -------------------------------------------------------------------


def test_the_echo_is_printed_before_the_work(
    a: Path,
    b: Path,
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before: list[str] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        before.append(capsys.readouterr().out)
        return merge_loras(*args, **kwargs)

    monkeypatch.setattr(cli_lora_merge, "merge_loras", spy)
    code, _, _ = run(capsys, "--out", dest, "--lora", a, "--strength", "0.4", "--lora", b,
                     "--weights", "global=0.5", "--no-hash")  # fmt: skip
    assert code == 0
    (echo,) = before
    assert "LoRA merge: 2 LoRAs (28 blocks)" in echo
    assert "  LoRA 1: a.safetensors  strength 0.4" in echo
    assert "  LoRA 2: b.safetensors  strength 1" in echo
    assert "    Weights: global=0.5" in echo and "    Weights: global=1" in echo
    assert "made for 28 blocks (a guess from its blocks; give --source-blocks" in echo
    assert "    Ranks of its modules: 2" in echo and "    Ranks of its modules: 3" in echo
    assert "  Target generation: 28 blocks (the largest among the LoRAs)" in echo
    assert "  Mode: concat (the ranks side by side, nothing is lost)" in echo
    assert "  Text encoder part: included" in echo
    assert "  Metadata: merged" in echo and "  Format: kohya" in echo
    assert "  Precision: keep (the type the factors of the first LoRA are stored in)" in echo
    assert "  Hash of the sources: no (--no-hash)" in echo
    assert f"  Output: {dest}" in echo and "Written:" not in echo


def test_the_echo_shows_every_option_back(
    a: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(
        capsys, "--out", dest, "--lora", a, "--no-te", "--metadata", "minimal",
        "--format", "peft", "--precision", "bf16", "--check",
    )  # fmt: skip
    assert code == 0
    assert "  Text encoder part: left out (--no-te)" in out
    assert "  Metadata: minimal" in out and "  Format: peft" in out
    assert "  Precision: bf16" in out and "  Hash of the sources: yes" in out
    assert "    Ranks of its modules: 2\n" in out


def test_a_smaller_lora_is_remapped_with_a_warning(
    work: Path, a: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    big = make_lora(work / "in", "big.safetensors", blocks=40, seed=3)
    code, out, _ = run(capsys, "--out", dest, "--lora", a, "--source-blocks", "28", "--lora", big)
    assert code == 0
    assert "made for 28 blocks (as you said), moved in memory to the target generation" in out
    assert "  Target generation: 40 blocks (the largest among the LoRAs)" in out
    assert "warning: " in out and "(reliability: da verificare su Anima)" in out


def test_the_stamp_decides_the_generation_and_the_echo_says_so(
    work: Path, a: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stamped = work / "in" / "stamped.safetensors"
    assert main(["remap", str(a), "--out", str(stamped), "--blocks", "40"]) == 0
    capsys.readouterr()
    code, out, _ = run(capsys, "--out", dest, "--lora", stamped, "--check")
    assert code == 0 and "(from the remap stamp of the file)" in out


# --- findings, space, check ----------------------------------------------------------------


def test_check_creates_nothing_and_prints_everything_but_the_result(
    work: Path, b: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    te = make_lora(work / "in", "te.safetensors", text_encoder=True)
    code, out, err = run(capsys, "--out", dest, "--lora", te, "--lora", b, "--check")
    assert (code, err) == (0, "")
    assert "warning: " in out and "(reliability:" in out
    assert "Disk space: the merged LoRA needs about " in out and " free in " in out
    assert "Check passed: 0 errors and 1 warning. Nothing was created." in out
    assert "Written:" not in out
    assert names_in_dir(work / "out") == []


def test_check_with_not_enough_disk_space_fails_and_creates_nothing(
    work: Path,
    a: Path,
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10, 9, 1))
    code, out, err = run(capsys, "--out", dest, "--lora", a, "--check")
    assert code == 1 and "not enough free disk space" in err
    assert "Check failed: 1 error and 0 warnings. The LoRA merge would not start." in out
    assert names_in_dir(work / "out") == []


def test_not_enough_disk_space_stops_a_real_run_before_anything_is_created(
    work: Path,
    a: Path,
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10, 9, 1))
    code, out, err = run(capsys, "--out", dest, "--lora", a)
    assert code == 1 and "not enough free disk space in" in err
    assert "the LoRA merge was not started because of the errors above. Nothing was created" in err
    assert "Written:" not in out and names_in_dir(work / "out") == []


def test_check_reports_a_destination_that_exists(
    a: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest.write_bytes(b"mine")
    code, out, err = run(capsys, "--out", dest, "--lora", a, "--check")
    assert code == 1 and "already exists" in err and "Check failed: 1 error" in out
    assert dest.read_bytes() == b"mine"


def test_a_destination_that_exists_is_refused_and_kept(
    a: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest.write_bytes(b"mine")
    code, out, err = run(capsys, "--out", dest, "--lora", a)
    assert code == 1 and "Nothing was created" in err and "Written:" not in out
    assert dest.read_bytes() == b"mine"


def test_a_destination_that_is_a_source_is_refused_and_the_source_is_untouched(
    work: Path, a: Path, b: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = a.read_bytes()
    code, out, err = run(capsys, "--out", a, "--lora", a, "--lora", b)
    assert code == 1 and "error:" in err and "Written:" not in out
    assert a.read_bytes() == before
    assert names_in_dir(work / "in") == ["a.safetensors", "b.safetensors"]


def test_the_same_file_twice_gives_the_core_warning(
    a: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, "--out", dest, "--lora", a, "--lora", a, "--check")
    assert code == 0 and "warning: " in out and "given 2 times" in out


# --- errors of the plan --------------------------------------------------------------------


def test_peft_with_a_text_encoder_part_says_to_add_no_te_or_choose_kohya(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    te = make_lora(work / "in", "te.safetensors", text_encoder=True)
    code, out, err = run(capsys, "--out", dest, "--lora", te, "--format", "peft")
    assert code == 1 and "Written:" not in out
    assert "PEFT" in err and "Add --no-te" in err and "--format kohya" in err
    assert names_in_dir(work / "out") == []


def test_peft_without_the_text_encoder_part_works(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    te = make_lora(work / "in", "te.safetensors", text_encoder=True)
    code, _, _ = run(capsys, "--out", dest, "--lora", te, "--format", "peft", "--no-te")
    assert code == 0
    assert set(dense_updates(dest)) == set(dense_updates(te)) - {
        m for m in dense_updates(te) if m.startswith("layers.")
    }


def test_no_te_leaves_the_text_encoder_part_out(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    te = make_lora(work / "in", "te.safetensors", text_encoder=True)
    code, out, _ = run(capsys, "--out", dest, "--lora", te, "--no-te")
    assert code == 0 and "Modules: 280 of the transformer, 0 of the text encoder" in out
    assert "Text encoder modules written" not in out and "you asked to leave out" in out


def test_a_rank_over_the_limit_in_concat_says_to_use_svd_or_fewer_loras(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    big = make_lora(work / "in", "big.safetensors", rank=2049)
    code, _, err = run(capsys, "--out", dest, "--lora", big, "--lora", big)
    assert code == 1 and "svd mode with a smaller rank" in err and "Nothing" not in err
    assert names_in_dir(work / "out") == []


def test_nothing_to_merge_is_exit_1(
    a: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, "--out", dest, "--lora", a, "--strength", "0")
    assert code == 1 and "no module is left to write" in err


def test_a_checkpoint_given_as_a_lora_is_refused(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.bake_helpers import make_checkpoint

    ckpt = make_checkpoint(work / "in", "ckpt.safetensors")
    code, out, err = run(capsys, "--out", dest, "--lora", ckpt)
    assert code == 1 and "error:" in err and out == ""
    assert names_in_dir(work / "out") == []


def test_a_missing_file_names_the_lora(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, "--out", dest, "--lora", work / "in" / "nope.safetensors")
    assert code == 1 and "LoRA 1 (nope.safetensors)" in err and "was not found" in err


def test_a_control_character_in_a_name_is_escaped(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    odd = make_lora(work / "in", "bad\x1bname.safetensors")
    code, out, err = run(capsys, "--out", dest, "--lora", odd, "--check")
    assert code == 0 and "bad\\x1bname.safetensors" in out and "\x1b" not in out


# --- Ctrl+C, failures and the pipe ----------------------------------------------------------


def _interrupt(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    def interrupted(*args: Any, progress: ProgressFn | None, **kwargs: Any) -> Any:
        def fail(done: int, total: int) -> None:
            raise error

        return merge_loras(*args, progress=fail, **kwargs)

    monkeypatch.setattr(cli_lora_merge, "merge_loras", interrupted)


def test_ctrl_c_during_the_merge_leaves_nothing_and_exits_130(
    work: Path,
    a: Path,
    b: Path,
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt(monkeypatch, KeyboardInterrupt())
    code, out, err = run(capsys, "--out", dest, "--lora", a, "--lora", b)
    assert code == 130 and "Written:" not in out
    assert "LoRA merge cancelled." in err and "Traceback" not in err
    assert names_in_dir(work / "out") == []


def test_a_write_failure_is_exit_1_and_leaves_nothing(
    work: Path,
    a: Path,
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt(monkeypatch, OSError(28, "No space left on device"))
    code, _, err = run(capsys, "--out", dest, "--lora", a)
    assert code == 1 and "error:" in err
    assert names_in_dir(work / "out") == []


def test_a_closed_pipe_is_exit_141(a: Path, dest: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdout", ClosedPipe(fail_on_write=True))
    assert main(["lora-merge", "--out", str(dest), "--lora", str(a)]) == 141


def test_the_progress_line_is_cleared_after_the_run_and_after_a_failure(
    a: Path, dest: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cleared: list[bool] = []
    monkeypatch.setattr(cli_lora_merge, "clear_progress", lambda stream: cleared.append(True))
    assert run(capsys, "--out", dest, "--lora", a)[0] == 0
    assert cleared == [True]
    _interrupt(monkeypatch, KeyboardInterrupt())
    assert run(capsys, "--out", dest.with_name("x.safetensors"), "--lora", a)[0] == 130
    assert cleared == [True, True]


def test_the_progress_goes_to_stderr_in_megabytes_on_a_terminal(
    a: Path, dest: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def fake(stream: Any, phase: str) -> ProgressFn:
        seen.append(phase)
        return lambda done, total: None

    monkeypatch.setattr(cli_lora_merge, "byte_progress", fake)
    assert run(capsys, "--out", dest, "--lora", a)[0] == 0
    assert seen == ["merge"]
