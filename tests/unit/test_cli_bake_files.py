"""`bake`: the option plumbing checked on the files written, and the cleanup after a failure."""

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_bake
from anima_merger.cli import main, print_lines
from anima_merger.core import lora_apply
from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.lora_apply import bake_loras
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_bake import BakeRecipe
from anima_merger.core.weights_text import parse_weights
from tests.synthetic import PREFIX_BASE
from tests.unit.bake_helpers import entry, make_checkpoint, make_lora, request_for
from tests.unit.cli_helpers import ClosedPipe
from tests.unit.conversion_helpers import names_in_dir


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["bake", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def work(tmp_path: Path) -> Path:
    for name in ("in", "out", "te"):
        (tmp_path / name).mkdir()
    return tmp_path


@pytest.fixture
def ckpt(work: Path) -> Path:
    return make_checkpoint(work / "in", "ckpt.safetensors")


@pytest.fixture
def lora(work: Path) -> Path:
    return make_lora(work / "in", "style.safetensors", text_encoder=True)


def recipe_of(path: Path) -> BakeRecipe:
    recipe = read_any_recipe(read_header(path))
    assert isinstance(recipe, BakeRecipe)
    return recipe


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dtypes(path: Path) -> set[str]:
    return {info.dtype for info in read_header(path).tensors.values()}


# --- the options reach the file -------------------------------------------------------------


def test_the_default_hashes_the_sources_and_writes_net_prefix(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = work / "out" / "o.safetensors"
    assert run(capsys, ckpt, "--out", dest, "--lora", lora)[0] == 0
    recipe = recipe_of(dest)
    assert recipe.checkpoint.sha256 == sha256(ckpt)
    assert [item.sha256 for item in recipe.loras] == [sha256(lora)]
    assert all(key.startswith("net.") for key in read_header(dest).tensors)


def test_no_hash_leaves_the_recipe_without_hashes(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = work / "out" / "o.safetensors"
    assert run(capsys, ckpt, "--out", dest, "--lora", lora, "--no-hash")[0] == 0
    recipe = recipe_of(dest)
    assert recipe.checkpoint.sha256 is None and recipe.loras[0].sha256 is None


def test_keep_prefix_keeps_the_prefix_of_the_checkpoint(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = "model.diffusion_model."
    assert other != PREFIX_BASE
    ckpt = make_checkpoint(work / "in", "aes.safetensors", prefix=other)
    lora = make_lora(work / "in", "style.safetensors")
    kept, default = work / "out" / "kept.safetensors", work / "out" / "default.safetensors"
    assert run(capsys, ckpt, "--out", kept, "--lora", lora, "--keep-prefix")[0] == 0
    assert run(capsys, ckpt, "--out", default, "--lora", lora)[0] == 0
    assert all(key.startswith(other) for key in read_header(kept).tensors)
    assert all(key.startswith(PREFIX_BASE) for key in read_header(default).tensors)
    assert recipe_of(kept).output_prefix == other


@pytest.mark.parametrize(("option", "dtype"), [("bf16", "BF16"), ("fp32", "F32"), ("fp16", "F16")])
def test_precision_sets_the_stored_type_of_the_changed_tensors(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str], option: str, dtype: str
) -> None:
    dest = work / "out" / "o.safetensors"
    assert run(capsys, ckpt, "--out", dest, "--lora", lora, "--precision", option)[0] == 0
    changed = [k for k in read_header(dest).tensors if ".self_attn.q_proj.weight" in k]
    assert changed and {read_header(dest).tensors[k].dtype for k in changed} == {dtype}
    assert recipe_of(dest).precision == option


def test_precision_keep_leaves_the_stored_type(
    work: Path, capsys: pytest.CaptureFixture[str], lora: Path
) -> None:
    ckpt = make_checkpoint(work / "in", "bf.safetensors", dtype="BF16")
    dest = work / "out" / "o.safetensors"
    assert run(capsys, ckpt, "--out", dest, "--lora", lora)[0] == 0
    assert dtypes(dest) == dtypes(ckpt)


def test_source_blocks_reaches_the_recipe_and_the_echo(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    big = make_checkpoint(work / "in", "big.safetensors", blocks=40)
    small = make_lora(work / "in", "small.safetensors", blocks=28)
    dest = work / "out" / "o.safetensors"
    code, out, _ = run(capsys, big, "--out", dest, "--lora", small, "--source-blocks", "28")
    assert code == 0 and "made for 28 blocks (as you said)" in out
    (item,) = recipe_of(dest).loras
    assert (item.source_blocks, item.source_assumed, item.mapped_blocks) == (28, False, 40)


def test_the_guess_is_recorded_as_a_guess_without_source_blocks(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    big = make_checkpoint(work / "in", "big.safetensors", blocks=40)
    small = make_lora(work / "in", "small.safetensors", blocks=28)
    dest = work / "out" / "o.safetensors"
    assert run(capsys, big, "--out", dest, "--lora", small)[0] == 0
    assert recipe_of(dest).loras[0].source_assumed is True


@pytest.mark.parametrize(
    "extra",
    [
        [],
        ["--precision", "bf16"],
        ["--keep-prefix", "--no-hash"],
    ],
)
def test_the_file_is_byte_identical_to_the_core_with_the_same_request(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    profile = detect_anima(read_header(ckpt)).profile
    dest = work / "out" / "cli.safetensors"
    args: list[str | Path] = [
        "--lora",
        lora,
        "--strength",
        "0.7",
        "--weights",
        "blocks.0-5=0.25",
        *extra,
    ]
    assert run(capsys, ckpt, "--out", dest, *args)[0] == 0
    options: dict[str, Any] = {}
    if "--precision" in extra:
        from anima_merger.core.precision import Precision

        options["precision"] = Precision.BF16
    if "--keep-prefix" in extra:
        options["output_prefix"] = None
        options["hash_sources"] = False
    request = request_for(
        ckpt, [entry(ckpt, lora, 0.7, parse_weights(profile, "blocks.0-5=0.25"))], **options
    )
    expected = work / "out" / "core.safetensors"
    bake_loras(request, expected, protected=[])
    assert dest.read_bytes() == expected.read_bytes()


# --- a LoRA that cannot be built is named ----------------------------------------------------


def test_a_bad_weights_text_names_its_lora(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    second = make_lora(work / "in", "second.safetensors", seed=5)
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors",
        "--lora", lora, "--lora", second, "--weights", "blocks.99=1",
    )  # fmt: skip
    assert code == 1 and "LoRA 2 (second.safetensors): " in err
    assert "LoRA 1" not in err


def test_a_missing_lora_file_names_its_position(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors",
        "--lora", lora, "--lora", work / "in" / "nope.safetensors",
    )  # fmt: skip
    assert code == 1 and "LoRA 2 (nope.safetensors): " in err and "was not found" in err


def test_a_usage_error_in_the_second_group_names_that_lora(
    work: Path, ckpt: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors",
        "--lora", "a.safetensors", "--strength", "1",
        "--lora", "b.safetensors", "--strength", "1", "--strength", "2",
    )  # fmt: skip
    assert code == 2 and "given twice for the LoRA 'b.safetensors'" in err


def test_the_same_lora_twice_warns_that_its_updates_add_up(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors",
        "--lora", lora, "--strength", "0.5", "--lora", lora, "--strength", "0.25",
    )  # fmt: skip
    assert code == 0 and "given 2 times" in out and "updates add up" in out
    assert len(recipe_of(work / "out" / "o.safetensors").loras) == 2


# --- the cleanup after a failure -------------------------------------------------------------


def _fail_after_publish(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(lora_apply, "_stats", boom)


@pytest.mark.parametrize("error", [KeyboardInterrupt(), OSError(5, "disk went away")])
def test_after_the_checkpoint_is_published_nothing_is_removed_and_the_message_is_true(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    _fail_after_publish(monkeypatch, error)
    dest = work / "out" / "o.safetensors"
    code, out, err = run(capsys, ckpt, "--out", dest, "--lora", lora, "--te-dir", work / "te")
    assert code == (130 if isinstance(error, KeyboardInterrupt) else 1)
    assert dest.exists() and (work / "te" / "style-te.safetensors").exists()
    assert "no output file was written" not in err and "Nothing was left behind" not in err
    assert "checkpoint was already written" in err and str(dest) in err
    assert "style-te.safetensors" in err and "kept" in err
    assert "Written:" not in out


def test_before_publishing_everything_is_removed_and_the_message_says_so(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = bake_loras

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        def press(done: int, total: int) -> None:
            raise KeyboardInterrupt

        return real(*args, **{**kwargs, "progress": press})

    monkeypatch.setattr(cli_bake, "bake_loras", interrupted)
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 130 and "Nothing was left behind" in err
    assert names_in_dir(work / "out") == [] and names_in_dir(work / "te") == []


def test_a_te_file_replaced_during_the_run_is_left_in_place_and_reported(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    te = work / "te" / "style-te.safetensors"

    def replace_then_fail(*args: Any, **kwargs: Any) -> Any:
        te.unlink()
        te.write_bytes(b"somebody else's file")
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_bake, "bake_loras", replace_then_fail)
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 130
    assert te.read_bytes() == b"somebody else's file"
    assert f"left in place: {te}" in err
    assert names_in_dir(work / "out") == []


def test_system_exit_during_the_bake_runs_the_same_cleanup(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def leave(*args: Any, **kwargs: Any) -> Any:
        raise SystemExit(3)

    monkeypatch.setattr(cli_bake, "bake_loras", leave)
    with pytest.raises(SystemExit):
        main(["bake", str(ckpt), "--out", str(work / "out" / "o.safetensors"),
              "--lora", str(lora), "--te-dir", str(work / "te")])  # fmt: skip
    assert names_in_dir(work / "te") == [] and names_in_dir(work / "out") == []


def test_a_closed_pipe_during_the_bake_ends_with_141_and_leaves_nothing(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def close_then_bake(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(os, "dup2", lambda src, dst: None)
        monkeypatch.setattr(sys, "stdout", ClosedPipe(fail_on_write=True))
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(cli_bake, "bake_loras", close_then_bake)
    code, _, _ = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 141
    assert names_in_dir(work / "te") == [] and names_in_dir(work / "out") == []


def test_a_broken_pipe_while_reporting_never_replaces_the_original_error(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_print = print_lines

    def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    def print_or_break(lines: Any, *, stderr: bool = False) -> None:
        if stderr:
            raise BrokenPipeError(32, "Broken pipe")
        real_print(lines)

    monkeypatch.setattr(cli_bake, "bake_loras", interrupted)
    monkeypatch.setattr(cli_bake, "print_lines", print_or_break)
    code, _, _ = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 130
    assert names_in_dir(work / "te") == []  # removed before anything was printed


# --- --check and the errors ------------------------------------------------------------------


def test_check_with_an_error_finding_and_te_dir_writes_nothing(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    big = make_lora(work / "in", "big.safetensors", blocks=40, text_encoder=True)
    code, out, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", big,
        "--te-dir", work / "te", "--check",
    )  # fmt: skip
    assert code == 1 and "error:" in err and "Check failed" in out
    assert names_in_dir(work / "te") == [] and names_in_dir(work / "out") == []


# --- the disk space --------------------------------------------------------------------------


def _small_disk(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    monkeypatch.setattr(cli_bake, "free_space", lambda folder: (1, free))


def test_a_real_run_checks_the_space_before_hashing_and_writing(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _small_disk(monkeypatch, 10)
    hashed: list[Any] = []
    monkeypatch.setattr(lora_apply, "hash_files", lambda *a, **k: hashed.append(1))
    code, out, err = run(capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora)
    assert code == 1 and "not enough free disk space" in err and "Disk space:" in out
    assert hashed == [] and names_in_dir(work / "out") == []


def test_the_te_files_count_in_the_estimate_and_the_te_folder_is_checked_too(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    te_dir = work / "te"

    def space(folder: Path) -> tuple[int, int]:
        # the TE folder is on another disk (device 2) that has almost nothing free
        return (2, 10) if folder == te_dir else (1, 10**12)

    monkeypatch.setattr(cli_bake, "free_space", space)
    code, out, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--te-dir", te_dir, "--check",
    )  # fmt: skip
    assert code == 1 and "not enough free disk space" in err and str(te_dir) in err
    assert "text encoder files" in out.lower()


def test_one_disk_needs_the_result_and_the_te_files_together(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anima_merger.core.lora_apply_plan import build_bake_plan
    from anima_merger.core.lora_apply_prepare import prepare

    request = request_for(ckpt, [entry(ckpt, lora)])
    result_only = build_bake_plan(request, prepare(request)).data_bytes
    # enough for the checkpoint alone, not for the checkpoint plus the text encoder files
    monkeypatch.setattr(cli_bake, "free_space", lambda folder: (1, result_only + 10))
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--te-dir", work / "te", "--check",
    )  # fmt: skip
    assert code == 1 and "not enough free disk space" in err
    code, _, _ = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora, "--check"
    )
    assert code == 0


def test_a_damaged_lora_file_names_its_position_and_keeps_the_header_advice(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = work / "in" / "broken.safetensors"
    broken.write_bytes(b"not a safetensors file at all")
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora, "--lora", broken
    )
    assert code == 1 and "LoRA 2 (broken.safetensors): " in err
    assert ".safetensors" in err and "never loaded" in err
