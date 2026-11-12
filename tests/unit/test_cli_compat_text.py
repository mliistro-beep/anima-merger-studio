"""The text of `compat`: overall light, one line per LoRA, the pairs table."""

import re
from pathlib import Path

import pytest

from anima_merger.cli_format import percent
from tests.unit.compat_cli_helpers import (
    cells,
    lora_pair_same,
    lora_pair_unrelated,
    run_compat,
    section,
    tagged_metadata,
)
from tests.unit.compat_helpers import factors_lora, random_fn, run_paths


def test_a_red_pair_prints_the_overall_light_with_every_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_same(tmp_path)
    report = run_paths(a, b)
    _, out, _ = run_compat(capsys, "--lora", a, "--lora", b)
    lines = section(out, "Overall light:")
    assert lines[0].startswith("Overall light: red")
    reasons = [line for line in lines[1:] if line.startswith("  - ")]
    assert len(reasons) == len(report.reasons) >= 2
    assert any(
        "cosine +1.00" in line and "one.safetensors (LoRA 1) and two.safetensors (LoRA 2)" in line
        for line in reasons
    )
    assert any("strength" in line for line in reasons)
    assert all("verify on Anima" in line for line in reasons)


def test_a_green_pair_says_that_no_conflict_was_measured(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    _, out, _ = run_compat(capsys, "--lora", a, "--lora", b)
    lines = section(out, "Overall light:")
    assert lines[0].startswith("Overall light: green")
    assert any("No sign of conflict was measured" in line for line in lines[1:])
    assert not any(line.startswith("  - ") for line in lines)


def test_two_loras_that_cancel_each_other_are_a_red_light_with_a_negative_cosine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_same(tmp_path)
    _, out, _ = run_compat(capsys, "--lora", a, "--strength", "1", "--lora", b, "--strength", "-1")
    # the same update subtracted: they cancel, cosine -1 (red for the cancelling)
    assert section(out, "Overall light:")[0].startswith("Overall light: red")
    assert "cosine -1.00" in out


def test_one_line_per_lora_with_name_strength_generation_and_shares(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = factors_lora(
        tmp_path, "mychar_a.safetensors", random_fn(1), modules="with_adaln",
        metadata=tagged_metadata("mychar"),
    )  # fmt: skip
    b = factors_lora(tmp_path, "plain_b.safetensors", random_fn(2), blocks=40)
    report = run_paths(a, b)
    _, out, _ = run_compat(
        capsys, "--lora", a, "--strength", "0.4", "--lora", b, "--source-blocks", "40"
    )
    lines = section(out, "LoRAs (2):")
    first, second = lines[1], lines[2]
    assert first.startswith("  LoRA 1: mychar_a.safetensors, strength 0.4, made for 28 blocks")
    assert "moved to 40 blocks in memory" in first
    assert f"prompt (k/v) share {percent(report.loras[0].kv_share)}" in first
    assert f"adaLN share {percent(report.loras[0].adaln_share)}" in first
    assert first.endswith("likely triggers: mychar")
    assert second.startswith("  LoRA 2: plain_b.safetensors, strength 1, made for 40 blocks")
    assert "moved" not in second
    assert second.endswith("likely triggers: none found")


def test_the_text_encoder_modules_of_a_lora_are_counted_on_its_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1), text_encoder=True)
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    report = run_paths(a, b)
    _, out, _ = run_compat(capsys, "--lora", a, "--lora", b)
    lines = section(out, "LoRAs (2):")
    assert f"text encoder modules: {report.loras[0].text_encoder_modules}" in lines[1]
    assert "text encoder modules" not in lines[2]


def test_the_pairs_table_has_one_row_per_pair_with_the_measures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [factors_lora(tmp_path, f"{n}.safetensors", random_fn(i)) for i, n in enumerate("abc")]
    report = run_paths(*paths)
    _, out, _ = run_compat(capsys, *[x for p in paths for x in ("--lora", p)])
    lines = section(out, "Pairs:")
    assert cells(lines[1]) == [
        "pair",
        "cosine",
        "overlap",
        "adjusted",
        "chance",
        "strength",
        "light",
    ]
    rows = [cells(line) for line in lines[2:] if re.match(r"\s+\d \+ \d\s", line)]
    assert [row[0] for row in rows] == ["1 + 2", "1 + 3", "2 + 3"]
    for row, pair in zip(rows, report.pairs, strict=True):
        total = pair.total
        assert row[1] == f"{total.cosine:+.3f}"
        assert row[2] == f"{total.overlap:.2f}"
        assert row[3] == f"{total.overlap_adjusted:.2f}"
        assert row[4] == f"{total.chance:.2f}"
        assert row[5] == f"{total.strength_ratio:.2f}"
        assert row[6] == pair.light.value
    assert any("above chance" in line for line in lines)


def test_a_measure_that_is_not_defined_is_shown_as_n_a(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    _, out, _ = run_compat(capsys, "--lora", a, "--lora", b, "--strength", "0")
    row = [line for line in section(out, "Pairs:") if re.match(r"\s+1 \+ 2\s", line)][0]
    assert cells(row)[1] == "n/a"
