"""The sum of all the LoRAs and the base checkpoint in the text of `compat`."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.cli_compat_sum import base_lines, combined_lines
from anima_merger.core.compat_types import Light
from anima_merger.core.compat_verdict import STRENGTH_RED_ABOVE, STRENGTH_YELLOW_FROM, sum_factor
from anima_merger.core.io import read_header
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_cli_helpers import block_of, run_compat, section
from tests.unit.compat_helpers import FactorFn, factors_lora, pattern_fn, random_fn, run, run_paths
from tests.unit.lora_merge_helpers import entry


def loras(folder: Path, count: int, *, same: bool = False) -> list[Path]:
    return [
        factors_lora(
            folder,
            f"l{n}.safetensors",
            pattern_fn([0, 1], [0, 1]) if same else random_fn(n + 1),
        )
        for n in range(count)
    ]


def argv_for(paths: list[Path]) -> list[str]:
    return [x for p in paths for x in ("--lora", str(p))]


def test_three_loras_get_the_line_of_the_sum_with_its_scaled_thresholds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = loras(tmp_path, 3, same=True)
    report = run_paths(*paths)
    _, out, _ = run_compat(capsys, *argv_for(paths))
    lines = section(out, "All the LoRAs together (3):")
    ratio = report.combined.strength_ratio
    assert ratio is not None and report.combined.total_light is not None
    assert f"{ratio:.2f} times the strongest alone" in lines[1]
    assert f"light {report.combined.total_light.value}" in lines[1]
    yellow = STRENGTH_YELLOW_FROM * sum_factor(3)
    red = STRENGTH_RED_ABOVE * sum_factor(3)
    limits = lines[2]
    assert f"yellow from {yellow:.2f}" in limits and f"red above {red:.2f}" in limits
    assert "sqrt(3 / 2)" in limits and "verify on Anima" in limits


def test_the_thresholds_grow_with_the_number_of_loras(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = loras(tmp_path, 4)
    _, out, _ = run_compat(capsys, *argv_for(paths))
    limits = section(out, "All the LoRAs together (4):")[2]
    assert f"yellow from {STRENGTH_YELLOW_FROM * sum_factor(4):.2f}" in limits
    assert "sqrt(4 / 2)" in limits


def test_the_blocks_that_have_a_light_are_listed_by_light(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    same = random_fn(1)

    def other(seed: int) -> FactorFn:
        far = random_fn(seed)
        return lambda m: same(m) if block_of(m) in range(14, 19) else far(m)

    paths = [
        factors_lora(tmp_path, f"l{n}.safetensors", fn)
        for n, fn in enumerate([other(10), other(20), other(30)])
    ]
    report = run_paths(*paths)
    lit = {row.block: row.light for row in report.combined.blocks if row.light is not Light.GREEN}
    assert set(lit) == set(range(14, 19)) and set(lit.values()) == {Light.YELLOW}
    _, out, _ = run_compat(capsys, *argv_for(paths))
    lines = section(out, "All the LoRAs together (3):")
    assert "  blocks with a light: yellow in blocks 14-18" in lines


def test_a_sum_without_a_lit_block_has_no_line_of_blocks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = run_compat(capsys, *argv_for(loras(tmp_path, 3)))
    assert not any("blocks with a light" in line for line in out.splitlines())


def test_two_loras_have_no_line_of_the_sum_because_the_pair_is_the_sum(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = run_compat(capsys, *argv_for(loras(tmp_path, 2)))
    assert "All the LoRAs together" not in out


def test_the_base_line_gives_the_relative_change_and_the_five_blocks_that_change_most(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = make_checkpoint(tmp_path, dtype="F32", seed=3)
    paths = loras(tmp_path, 2)
    report = run([entry(paths[0], 0.4), entry(paths[1], 0.4)], base=read_header(base))
    _, out, _ = run_compat(
        capsys, "--lora", paths[0], "--strength", "0.4", "--lora", paths[1], "--strength", "0.4",
        "--base", base,
    )  # fmt: skip
    lines = section(out, "Base checkpoint:")
    change = report.combined.relative_to_touched_base
    assert change is not None
    assert f"changes the weights it touches by {change * 100:.2f}%" in lines[0]
    ranked = sorted(
        (r for r in report.combined.blocks if r.relative_to_touched_base is not None),
        key=lambda r: (-(r.relative_to_touched_base or 0.0), r.block),
    )[:5]
    wanted = ", ".join(
        f"{r.block} ({(r.relative_to_touched_base or 0) * 100:.2f}%)" for r in ranked
    )
    assert any(line.strip() == f"blocks that change most: {wanted}" for line in lines)
    text = " ".join(lines)
    assert "Only the tensors" in text and "no light yet" in text
    assert "certo" in lines[0]


def test_there_is_no_base_line_without_a_base(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = run_compat(capsys, *argv_for(loras(tmp_path, 2)))
    assert "Base checkpoint" not in out
    report = run_paths(*loras(tmp_path, 2))
    assert base_lines(report) == []
    assert combined_lines(report) == []


def test_modules_whose_base_tensor_could_not_be_read_are_said(tmp_path: Path) -> None:
    base = make_checkpoint(tmp_path, dtype="F32", seed=3)
    report = run([entry(p) for p in loras(tmp_path, 2)], base=read_header(base))
    partial = replace(report, combined=replace(report.combined, base_unread_modules=3))
    text = " ".join(base_lines(partial))
    assert "3 modules changed by a LoRA could not be read from the base" in text
    assert "left out of the number" in text
    assert "could not be read" not in " ".join(base_lines(report))


def test_a_base_without_a_changed_block_lists_no_blocks(tmp_path: Path) -> None:
    base = make_checkpoint(tmp_path, dtype="F32", seed=3)
    report = run([entry(p) for p in loras(tmp_path, 2)], base=read_header(base))
    blocks = tuple(replace(row, relative_to_touched_base=None) for row in report.combined.blocks)
    bare = replace(report, combined=replace(report.combined, blocks=blocks))
    lines = base_lines(bare)
    assert lines[0].startswith("Base checkpoint:")
    assert not any("blocks that change most" in line for line in lines)


def test_a_given_base_with_nothing_readable_says_so(tmp_path: Path) -> None:
    base = make_checkpoint(tmp_path, dtype="F32", seed=3)
    report = run([entry(p) for p in loras(tmp_path, 2)], base=read_header(base))
    nothing = replace(
        report,
        combined=replace(
            report.combined, relative_to_touched_base=None, base_norm=None, base_unread_modules=4
        ),
    )
    lines = base_lines(nothing)
    assert len(lines) == 1 and lines[0].startswith("Base checkpoint: no change could be measured")
    assert "4 modules" in lines[0]
