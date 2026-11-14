"""The `anima-merger compat-fix` command, driven through main() on tiny synthetic LoRAs."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from anima_merger import __version__, cli_compat_fix
from anima_merger.cli import main
from anima_merger.cli_format import format_size
from anima_merger.core import compat_fix
from anima_merger.core.analyze_export import write_json
from anima_merger.core.compat_fix import (
    check_compat_fix,
    estimate_compat_fix_bytes,
    run_compat_fix,
)
from anima_merger.core.compat_fix_plan import build_fix_plan
from anima_merger.core.compat_fix_tensors import fixed_tensors
from anima_merger.core.io import read_header
from anima_merger.core.jobs import ProgressFn
from anima_merger.core.lora_merge_prepare import prepare_merge
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_lora_fix import LoraFixRecipe
from tests.unit.cli_helpers import ClosedPipe
from tests.unit.compat_fix_helpers import (
    first_blocks,
    fix_request,
    in_blocks,
    tensors_of,
    two_loras,
)
from tests.unit.compat_helpers import factors_lora, random_fn
from tests.unit.conversion_helpers import names_in_dir


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["compat-fix", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def work(tmp_path: Path) -> Path:
    for name in ("in", "out"):
        (tmp_path / name).mkdir()
    return tmp_path


@pytest.fixture
def pair(work: Path) -> tuple[Path, Path]:
    return two_loras(work / "in", only=first_blocks(3))


@pytest.fixture
def dest(work: Path) -> Path:
    return work / "out" / "fixed.safetensors"


@pytest.fixture
def json_dest(work: Path) -> Path:
    return work / "out" / "report.json"


def base(pair: tuple[Path, Path], dest: Path, *extra: str | Path) -> list[str | Path]:
    return ["--keep", pair[0], "--fix", pair[1], "--out", dest, *extra]


# --- a real run ----------------------------------------------------------------------------


def test_a_run_writes_a_file_that_reads_back_with_the_recipe(
    pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, *base(pair, dest))
    assert (code, err) == (0, "")
    header = read_header(dest)
    assert header.path == dest
    recipe = read_any_recipe(header)
    assert isinstance(recipe, LoraFixRecipe)
    assert recipe.reference.sha256 is not None and recipe.fix.sha256 is not None
    assert (recipe.side, recipe.amount, recipe.directions) == ("output", 1.0, "all")
    assert f"Written: {dest} (" in out


def test_the_file_is_the_one_the_core_writes_for_the_same_request(
    work: Path, pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(capsys, *base(pair, dest, "--side", "input", "--amount", "0.5"))[0] == 0
    other = work / "out" / "core.safetensors"
    request = fix_request(*pair, side="input", amount=0.5)
    run_compat_fix(request, other, protected=[])
    mine, core = tensors_of(dest), tensors_of(other)
    assert mine.keys() == core.keys()
    assert all(mine[name].equal(core[name]) for name in core if name != "__metadata__")


def test_the_report_is_printed_before_the_file_line_and_ends_with_the_next_step(
    pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = run(capsys, *base(pair, dest))
    lines = out.splitlines()
    assert lines[0] == "Conflict fix: fix.safetensors against ref.safetensors (28 blocks)"
    for text in (
        "  Side: output (only the up matrices change)",
        "  Amount: 1 (all of the common part)",
        "  Directions: all",
        "  Blocks: every block",
        "  Precision: keep (the type the LoRA to fix is stored in)",
        "  Metadata: first",
        "  Hash of the sources: yes",
        f"  Output: {dest}",
    ):
        assert text in lines
    assert any(
        x.startswith("  Reference (kept as it is): ref.safetensors, made for 28") for x in lines
    )
    assert any(
        x.startswith("  LoRA to fix (written again as a new file): fix.safetensors") for x in lines
    )
    at = {key: next(i for i, x in enumerate(lines) if x.startswith(key)) for key in (
        "Disk space:", "Result of the fix", "Before and after", "Modules of the LoRA to fix",
        "Findings", "Reliability:", "Written:", "The recipe is saved", "Next:",
    )}  # fmt: skip
    assert list(at.values()) == sorted(at.values())
    assert "da verificare su Anima" in out.splitlines()[-1]
    assert f"anima-merger compat --lora {pair[0]} --lora {dest}" in out
    assert "  total " in out and "  block 0 " in out and "  self_attn " in out


def test_the_table_shows_the_cosine_the_overlap_and_what_remains(
    pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = run(capsys, *base(pair, dest))
    header = next(x for x in out.splitlines() if x.lstrip().startswith("modules"))
    assert "cosine" in header and "overlap" in header and "remains" in header
    total = next(x for x in out.splitlines() if x.startswith("  total "))
    assert "->" in total and "%" in total


def test_the_space_of_a_real_run_is_the_exact_size_worked_out_from_the_headers(
    pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = run(capsys, *base(pair, dest))
    line = next(x for x in out.splitlines() if x.startswith("Disk space:"))
    assert "needs about" in line and "at most" not in line
    expected = estimate_compat_fix_bytes(fix_request(*pair))
    assert expected == dest.stat().st_size
    assert format_size(expected) in line


@pytest.mark.parametrize(
    "extra", [("--precision", "bf16"), ("--precision", "fp16", "--metadata", "all")]
)
def test_the_space_line_of_a_real_run_never_under_estimates(
    work: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str], extra: tuple[str, ...]
) -> None:
    real = work / "out" / "x.safetensors"
    _, out, _ = run(capsys, *base(pair, real, *extra))
    line = next(x for x in out.splitlines() if x.startswith("Disk space:"))
    assert format_size(real.stat().st_size) in line


def test_a_real_run_reads_the_factors_once(
    pair: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: list[str] = []
    real_tensors = fixed_tensors

    def counting(*args: Any, **kwargs: Any) -> Any:
        reads.append("started")
        return real_tensors(*args, **kwargs)

    monkeypatch.setattr(compat_fix, "fixed_tensors", counting)
    done: list[tuple[int, int]] = []

    def watch(stream: Any, phase: str) -> ProgressFn:
        return lambda current, total: done.append((current, total))

    monkeypatch.setattr(cli_compat_fix, "byte_progress", watch)
    assert run(capsys, *base(pair, dest, "--no-hash"))[0] == 0
    assert reads == ["started"]
    request = fix_request(*pair)
    plan_bytes = build_fix_plan(request, prepare_merge(request.merge_request())).read_bytes
    assert done and {total for _, total in done} == {plan_bytes}
    assert max(current for current, _ in done) == plan_bytes  # every factor once, not twice


def test_every_option_reaches_the_recipe(
    pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = base(
        pair, dest, "--side", "input", "--amount", "0.33", "--directions", "2", "--blocks",
        "0-1", "--precision", "bf16", "--metadata", "merged", "--no-hash",
        "--keep-source-blocks", "28", "--fix-source-blocks", "28",
    )  # fmt: skip
    code, out, err = run(capsys, *argv)
    assert (code, err) == (0, "")
    recipe = read_any_recipe(read_header(dest))
    assert isinstance(recipe, LoraFixRecipe)
    assert (recipe.side, recipe.amount, recipe.directions) == ("input", 0.33, 2)
    assert recipe.blocks == (0, 1) and recipe.precision == "bf16" and recipe.metadata == "merged"
    assert recipe.reference.sha256 is None and recipe.fix.sha256 is None
    assert "(as you said)" in out and "no (--no-hash)" in out
    assert "BF16" in {info.dtype for info in read_header(dest).tensors.values()}


def test_a_limit_to_blocks_prints_the_note_that_the_total_does_not_go_to_zero(
    pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = run(capsys, *base(pair, dest, "--blocks", "1"))
    assert "do not go to 0 in total" in out
    assert "  Blocks: 1 (the other blocks are copied as they are)" in out
    assert "copied, outside the blocks chosen:" in out


def test_the_recipe_command_shows_the_full_text_of_what_was_written(
    pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(capsys, *base(pair, dest))[0] == 0
    assert main(["recipe", str(dest)]) == 0
    text = capsys.readouterr().out
    assert "Operation: LoRA conflict fix" in text and "ref.safetensors" in text
    assert f"App version: {__version__}" in text


# --- one pass -------------------------------------------------------------------------------


def test_a_real_run_does_not_call_the_check(
    pair: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli_compat_fix, "check_compat_fix", lambda *a, **k: pytest.fail("the check was called")
    )
    calls: list[int] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return run_compat_fix(*args, **kwargs)

    monkeypatch.setattr(cli_compat_fix, "run_compat_fix", spy)
    assert run(capsys, *base(pair, dest))[0] == 0
    assert calls == [1]


def test_check_calls_the_check_and_never_the_run(
    pair: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli_compat_fix, "run_compat_fix", lambda *a, **k: pytest.fail("the run was called")
    )
    assert run(capsys, *base(pair, dest, "--check"))[0] == 0


def test_a_minus_zero_amount_is_a_plain_zero_in_the_recipe_and_the_json(
    pair: tuple[Path, Path], dest: Path, json_dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(capsys, *base(pair, dest, "--amount", "-0", "--json", json_dest))[0] == 0
    assert '"amount": 0.0' in json_dest.read_text(encoding="utf-8")
    assert '"amount": -0.0' not in json_dest.read_text(encoding="utf-8")
    recipe = read_any_recipe(read_header(dest))
    assert isinstance(recipe, LoraFixRecipe) and str(recipe.amount) == "0.0"


# --- --check --------------------------------------------------------------------------------


def test_check_prints_the_same_report_with_the_exact_size_and_creates_nothing(
    work: Path, pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = names_in_dir(work / "out")
    code, out, err = run(capsys, *base(pair, dest, "--check"))
    assert (code, err) == (0, "")
    assert names_in_dir(work / "out") == before and not dest.exists()
    exact = check_compat_fix(fix_request(*pair), dest).estimated_bytes
    line = next(x for x in out.splitlines() if x.startswith("Disk space:"))
    assert "needs about" in line and "at most" not in line
    assert f"{exact} B" in line or f"{exact / 1000:.1f} KB" in line
    assert "Before and after the fix" in out and "Findings (" in out
    assert out.splitlines()[-1] == "Check passed: 1 warning. No LoRA was created."
    assert "Written:" not in out and "Next:" not in out


def test_check_gives_the_numbers_of_the_real_run(
    work: Path, pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, checked, _ = run(capsys, *base(pair, dest, "--check", "--blocks", "0-1"))
    _, real, _ = run(capsys, *base(pair, dest, "--blocks", "0-1"))
    table = [x for x in checked.splitlines() if x.startswith(("  total", "  block"))]
    assert table and all(x in real.splitlines() for x in table)


def test_check_with_a_destination_that_exists_fails_and_touches_nothing(
    pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest.write_bytes(b"mine")
    code, _, err = run(capsys, *base(pair, dest, "--check"))
    assert code == 1 and "error:" in err and dest.read_bytes() == b"mine"


# --- --json ---------------------------------------------------------------------------------


def test_json_holds_the_report_and_the_recipe_after_a_run(
    pair: tuple[Path, Path], dest: Path, json_dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, *base(pair, dest, "--json", json_dest))
    assert code == 0 and out.splitlines()[-1].startswith("JSON written")
    assert f"JSON written: {json_dest} (" in out
    document = json.loads(json_dest.read_text(encoding="utf-8"))
    assert (document["kind"], document["mode"], document["file"]) == (
        "compat_fix", "run", "fixed.safetensors",
    )  # fmt: skip
    assert document["recipe"]["schema_version"] == 5
    assert document["size_bytes"] == dest.stat().st_size
    assert document["report"]["counts"]["corrected"] > 0


def test_json_is_also_written_with_check(
    pair: tuple[Path, Path], dest: Path, json_dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, *base(pair, dest, "--check", "--json", json_dest))
    assert code == 0 and not dest.exists()
    assert json.loads(json_dest.read_text(encoding="utf-8"))["mode"] == "check"
    assert out.splitlines()[-1] == (
        "Check passed: 1 warning. No LoRA was created (the JSON was written)."
    )


@pytest.mark.parametrize("name", ["exists.json", "report.txt"])
def test_a_refused_json_name_stops_the_run_before_any_work(
    work: Path,
    pair: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    refused = work / "out" / name
    refused.write_text("mine", encoding="utf-8")
    monkeypatch.setattr(cli_compat_fix, "read_header", lambda path: pytest.fail("work started"))
    code, out, err = run(capsys, *base(pair, dest, "--json", refused))
    assert code == 1 and "error:" in err and out == ""
    assert refused.read_text(encoding="utf-8") == "mine" and not dest.exists()


def test_a_json_that_cannot_be_written_after_the_lora_keeps_the_lora_and_says_so(
    pair: tuple[Path, Path],
    dest: Path,
    json_dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(document: object, path: object) -> Path:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli_compat_fix, "write_json", fail)
    code, out, err = run(capsys, *base(pair, dest, "--json", json_dest))
    assert code == 1 and dest.exists() and read_header(dest)
    assert "the JSON was not written" in err and "The LoRA is kept and not touched" in err
    assert str(dest) in err and "--check --json NEW.json" in err
    assert "Written:" in out and not json_dest.exists()


def test_a_json_that_cannot_be_written_with_check_is_exit_1_and_no_passed_line(
    pair: tuple[Path, Path],
    dest: Path,
    json_dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(document: object, path: object) -> Path:
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(cli_compat_fix, "write_json", fail)
    code, out, err = run(capsys, *base(pair, dest, "--check", "--json", json_dest))
    assert code == 1 and "the JSON was not written" in err and "LoRA is kept" not in err
    assert "Check passed" not in out and not dest.exists()


# --- exit codes -----------------------------------------------------------------------------


def test_the_same_file_twice_is_exit_1_and_creates_nothing(
    work: Path, pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, "--keep", pair[0], "--fix", pair[0], "--out", dest)
    assert code == 1 and "same file" in err and names_in_dir(work / "out") == []


def test_nothing_to_correct_is_exit_1_and_creates_nothing(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ref = factors_lora(work / "in", "r.safetensors", random_fn(1), only=in_blocks(5))
    fix = factors_lora(work / "in", "f.safetensors", random_fn(2), only=in_blocks(0))
    code, out, err = run(capsys, "--keep", ref, "--fix", fix, "--out", dest)
    assert code == 1 and "error:" in err and "Written:" not in out
    assert names_in_dir(work / "out") == []


def test_loras_of_different_generations_are_exit_1(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ref = factors_lora(work / "in", "r.safetensors", random_fn(1), only=in_blocks(0, 1))
    fix = factors_lora(
        work / "in", "f.safetensors", random_fn(2), blocks=40, only=in_blocks(0, 1, 30)
    )
    code, _, err = run(capsys, "--keep", ref, "--fix", fix, "--out", dest)
    assert code == 1 and "generation" in err and names_in_dir(work / "out") == []


def test_blocks_the_generation_does_not_have_are_exit_1(
    work: Path, pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, *base(pair, dest, "--blocks", "40"))
    assert code == 1 and "error:" in err and names_in_dir(work / "out") == []


def test_a_wrong_source_generation_is_exit_1(
    work: Path, pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, *base(pair, dest, "--keep-source-blocks", "33"))
    assert code == 1 and "error:" in err and names_in_dir(work / "out") == []


def test_a_missing_lora_is_exit_1_with_what_to_do(
    work: Path, pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, "--keep", work / "no.safetensors", "--fix", pair[1], "--out", dest)
    assert code == 1 and "was not found" in err and "Traceback" not in err


@pytest.mark.parametrize("name", ["fixed.bin", "fixed"])
def test_a_destination_that_is_not_safetensors_is_exit_1(
    work: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str], name: str
) -> None:
    code, _, err = run(capsys, *base(pair, work / "out" / name))
    assert code == 1 and "error:" in err and names_in_dir(work / "out") == []


def test_a_destination_that_exists_or_is_a_source_is_exit_1_and_untouched(
    pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest.write_bytes(b"mine")
    assert run(capsys, *base(pair, dest))[0] == 1 and dest.read_bytes() == b"mine"
    before = pair[1].read_bytes()
    assert run(capsys, *base(pair, pair[1]))[0] == 1 and pair[1].read_bytes() == before


def test_sources_are_never_changed(
    pair: tuple[Path, Path], dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = [p.read_bytes() for p in pair]
    assert run(capsys, *base(pair, dest))[0] == 0
    assert [p.read_bytes() for p in pair] == before


def test_not_enough_disk_space_stops_a_real_run_before_anything_is_created(
    work: Path,
    pair: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10, 9, 1))
    code, out, err = run(capsys, *base(pair, dest))
    assert code == 1 and "not enough free disk space in" in err
    assert (
        "the conflict fix was not started because of the errors above. Nothing was created" in err
    )
    assert "Written:" not in out and names_in_dir(work / "out") == []


def test_check_with_not_enough_disk_space_fails(
    work: Path,
    pair: tuple[Path, Path],
    dest: Path,
    json_dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10, 9, 1))
    code, out, err = run(capsys, *base(pair, dest, "--check", "--json", json_dest))
    assert code == 1 and "not enough free disk space" in err
    assert "Check failed: 1 error. The conflict fix would not start. Nothing was created." in out
    assert names_in_dir(work / "out") == []


# --- Ctrl+C, failures and the pipe ----------------------------------------------------------


def _interrupt(monkeypatch: pytest.MonkeyPatch, name: str, error: BaseException) -> None:
    real: Any = {"run_compat_fix": run_compat_fix, "check_compat_fix": check_compat_fix}[name]

    def interrupted(*args: Any, progress: ProgressFn | None = None, **kwargs: Any) -> Any:
        def fail(done: int, total: int) -> None:
            raise error

        return real(*args, progress=fail, **kwargs)

    monkeypatch.setattr(cli_compat_fix, name, interrupted)


def test_ctrl_c_during_the_run_leaves_nothing_and_exits_130(
    work: Path,
    pair: tuple[Path, Path],
    dest: Path,
    json_dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt(monkeypatch, "run_compat_fix", KeyboardInterrupt())
    code, out, err = run(capsys, *base(pair, dest, "--json", json_dest))
    assert code == 130 and "Written:" not in out
    assert "Conflict fix cancelled." in err and "Traceback" not in err
    assert names_in_dir(work / "out") == []


def test_ctrl_c_while_the_json_is_written_says_the_lora_is_already_written(
    pair: tuple[Path, Path],
    dest: Path,
    json_dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(document: object, path: object) -> Path:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_compat_fix, "write_json", interrupted)
    code, out, err = run(capsys, *base(pair, dest, "--json", json_dest))
    assert code == 130 and "Traceback" not in err
    assert "Conflict fix cancelled" not in err
    assert f"The LoRA is already written and complete at {dest}" in err
    assert "the JSON was not written" in err and "--check --json NEW.json" in err
    assert read_header(dest) and not json_dest.exists()
    assert "Written:" in out


def test_ctrl_c_while_the_report_is_printed_says_the_lora_is_already_written(
    pair: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_compat_fix, "result_lines", interrupted)
    code, _, err = run(capsys, *base(pair, dest))
    assert code == 130 and "Conflict fix cancelled" not in err
    assert f"The LoRA is already written and complete at {dest}" in err
    assert "no JSON was asked for" in err and read_header(dest)


def test_ctrl_c_after_the_json_is_written_says_both_files_are_there(
    pair: tuple[Path, Path],
    dest: Path,
    json_dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_write = write_json

    def then_interrupted(document: dict[str, object], path: Path) -> Path:
        real_write(document, path)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_compat_fix, "write_json", then_interrupted)
    code, _, err = run(capsys, *base(pair, dest, "--json", json_dest))
    assert code == 130 and f"The LoRA is already written and complete at {dest}" in err
    assert f"the JSON is written at {json_dest}" in err and json_dest.exists()


def test_a_closed_pipe_after_the_lora_is_written_says_so_and_is_still_exit_141(
    pair: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def closed(*args: Any, **kwargs: Any) -> Any:
        raise BrokenPipeError(32, "Broken pipe")

    class Open(ClosedPipe):
        def flush(self) -> None:
            pass

    monkeypatch.setattr(cli_compat_fix, "result_lines", closed)
    monkeypatch.setattr("sys.stdout", Open(fail_on_write=False))
    assert main(["compat-fix", *(str(a) for a in base(pair, dest))]) == 141
    err = capsys.readouterr().err
    assert f"The LoRA is already written and complete at {dest}" in err
    assert read_header(dest)


def test_ctrl_c_during_a_check_leaves_nothing_and_exits_130(
    work: Path,
    pair: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt(monkeypatch, "check_compat_fix", KeyboardInterrupt())
    code, _, err = run(capsys, *base(pair, dest, "--check"))
    assert code == 130 and "Conflict fix cancelled." in err
    assert names_in_dir(work / "out") == []


def test_a_write_failure_is_exit_1_and_leaves_nothing(
    work: Path,
    pair: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt(monkeypatch, "run_compat_fix", OSError(28, "No space left on device"))
    code, _, err = run(capsys, *base(pair, dest))
    assert code == 1 and "error:" in err
    assert names_in_dir(work / "out") == []


def test_a_closed_pipe_is_exit_141(
    pair: tuple[Path, Path], dest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.stdout", ClosedPipe(fail_on_write=True))
    assert main(["compat-fix", *(str(a) for a in base(pair, dest))]) == 141


def test_the_progress_line_is_cleared_after_the_run_the_check_and_a_failure(
    pair: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleared: list[bool] = []
    monkeypatch.setattr(cli_compat_fix, "clear_progress", lambda stream: cleared.append(True))
    assert run(capsys, *base(pair, dest))[0] == 0
    assert cleared == [True]
    other = dest.with_name("c.safetensors")
    assert run(capsys, *base(pair, other, "--check"))[0] == 0
    assert cleared == [True, True]
    _interrupt(monkeypatch, "run_compat_fix", KeyboardInterrupt())
    assert run(capsys, *base(pair, dest.with_name("x.safetensors")))[0] == 130
    assert cleared == [True, True, True]


def test_the_progress_goes_to_stderr_in_megabytes_for_the_check_and_the_run(
    pair: tuple[Path, Path],
    dest: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def fake(stream: Any, phase: str) -> ProgressFn:
        seen.append(phase)
        return lambda done, total: None

    monkeypatch.setattr(cli_compat_fix, "byte_progress", fake)
    assert run(capsys, *base(pair, dest, "--check"))[0] == 0
    assert run(capsys, *base(pair, dest))[0] == 0
    assert seen == ["check", "fix"]


# --- safe text ------------------------------------------------------------------------------


def test_a_name_with_control_characters_never_reaches_the_terminal(
    work: Path, dest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ref = factors_lora(work / "in", "ref\x1b[31m.safetensors", random_fn(1), only=in_blocks(0))
    fix = factors_lora(work / "in", "fix\x07.safetensors", random_fn(2), only=in_blocks(0))
    code, out, err = run(capsys, "--keep", ref, "--fix", fix, "--out", dest)
    assert code == 0
    assert "\x1b" not in out + err and "\x07" not in out + err
    assert "ref\\x1b[31m.safetensors" in out
