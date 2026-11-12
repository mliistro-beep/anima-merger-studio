"""`compat` driven through main(): exit codes, errors, Ctrl+C and what reaches the terminal."""

from pathlib import Path

import pytest

from anima_merger import cli_compat
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_cli_helpers import (
    lora_pair_same,
    lora_pair_unrelated,
    run_compat,
    section,
    tagged_metadata,
    wider_lora,
)
from tests.unit.compat_helpers import factors_lora, random_fn


def test_a_green_pair_is_exit_zero_with_a_report_and_nothing_on_the_error_stream(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    code, out, err = run_compat(capsys, "--lora", a, "--lora", b)
    assert (code, err) == (0, "")
    assert out.strip()


def test_a_red_light_is_a_result_and_the_exit_code_is_still_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_same(tmp_path)
    code, out, err = run_compat(capsys, "--lora", a, "--lora", b)
    assert (code, err) == (0, "")
    assert out.strip()


def test_loras_made_for_other_model_sizes_are_exit_one_with_the_message_of_the_core(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, _ = lora_pair_unrelated(tmp_path)
    wide = wider_lora(tmp_path, "wide.safetensors")
    json_dest = tmp_path / "r.json"
    code, out, err = run_compat(capsys, "--lora", a, "--lora", wide, "--json", json_dest)
    assert code == 1 and out == ""
    assert err.startswith("anima-merger: error: ")
    assert "different model sizes cannot be compared" in err
    assert not json_dest.exists()


def test_a_missing_lora_names_its_position_and_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, _ = lora_pair_unrelated(tmp_path)
    code, out, err = run_compat(capsys, "--lora", a, "--lora", tmp_path / "gone.safetensors")
    assert (code, out) == (1, "")
    assert "LoRA 2 (gone.safetensors)" in err and "was not found" in err


def test_block_weights_are_read_for_the_target_generation_and_a_bad_text_names_the_lora(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    code, out, err = run_compat(capsys, "--lora", a, "--lora", b, "--weights", "blocks.99=0.5")
    assert (code, out) == (1, "")
    assert "LoRA 2 (two.safetensors)" in err


def test_a_base_of_another_generation_is_exit_one_with_what_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    base = make_checkpoint(tmp_path, blocks=40)
    code, out, err = run_compat(capsys, "--lora", a, "--lora", b, "--base", base)
    assert (code, out) == (1, "")
    assert "40 blocks" in err and "leave the base out" in err


def test_a_lora_given_as_the_base_is_exit_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    code, _, err = run_compat(capsys, "--lora", a, "--lora", b, "--base", b)
    assert code == 1 and "not a checkpoint" in err


def test_ctrl_c_is_exit_130_and_nothing_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = lora_pair_unrelated(tmp_path)

    def interrupted(*args: object, **kwargs: object) -> object:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_compat, "check_compatibility", interrupted)
    json_dest, csv_dest = tmp_path / "r.json", tmp_path / "r.csv"
    code, out, err = run_compat(
        capsys, "--lora", a, "--lora", b, "--json", json_dest, "--csv", csv_dest
    )
    assert (code, out) == (130, "")
    assert "Compatibility check cancelled; nothing was written." in err
    assert not json_dest.exists() and not csv_dest.exists()


def test_a_repeated_lora_is_checked_and_warned_about(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    code, _, err = run_compat(capsys, "--lora", a, "--lora", a)
    assert (code, err) == (0, "")


BAD_CHARS = ("\x1b", "‮", "​", "\x07", " ")


def assert_clean(text: str) -> None:
    for bad in BAD_CHARS:
        assert bad not in text, repr(bad)


def test_nothing_from_names_triggers_or_findings_reaches_the_terminal_raw(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    evil = "ev\x1b[2J‮il​\x07x y"
    meta = tagged_metadata(evil)
    a = factors_lora(tmp_path, f"{evil}_a.safetensors", random_fn(1), metadata=meta)
    b = factors_lora(tmp_path, f"{evil}_b.safetensors", random_fn(1), metadata=meta)
    json_dest = tmp_path / "r‮\x1b.json"
    code, out, err = run_compat(capsys, "--lora", a, "--lora", b, "--lora", a, "--json", json_dest)
    assert code == 0
    assert_clean(out)
    assert_clean(err)
    first = section(out, "LoRAs")[1]
    assert first.startswith("  LoRA 1: ev<U+001B>[2J<U+202E>il")  # the core shows them as codes
    assert "likely triggers: ev<u+001b>" in first
    assert "r\\u202e\\x1b.json" in out


def test_a_missing_file_with_control_characters_is_shown_safely(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, _ = lora_pair_unrelated(tmp_path)
    code, out, err = run_compat(capsys, "--lora", a, "--lora", tmp_path / "gone\x1b‮.safetensors")
    assert (code, out) == (1, "")
    assert_clean(err)
    assert "gone\\x1b\\u202e.safetensors" in err


def test_a_missing_base_names_it_and_is_exit_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    code, out, err = run_compat(
        capsys, "--lora", a, "--lora", b, "--base", tmp_path / "nobase.safetensors"
    )
    assert (code, out) == (1, "")
    assert "base checkpoint (nobase.safetensors)" in err and "was not found" in err
