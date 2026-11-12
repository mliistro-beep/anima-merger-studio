"""The per-block map of `compat`: the worst pair, every pair, the signed bar, the lights."""

import re
from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.cli_compat_blocks import bar_of, block_map_lines, worst_pair
from anima_merger.core.compat_types import Light, PairResult
from tests.synthetic import LoraModule
from tests.unit.compat_cli_helpers import (
    block_of,
    collide_in,
    run_compat,
    section,
)
from tests.unit.compat_helpers import Factors, factors_lora, random_fn, run_paths

ROW = re.compile(
    r"^\s+(?P<block>\d+)\s+(?P<a>\d+\.\d)%\s+(?P<b>\d+\.\d)%\s+(?P<cos>\S+)\s+(?P<bar>[+-]*)\s+"
    r"(?P<overlap>\S+)\s+(?P<strength>\S+)\s+(?P<light>[GYR.])(?P<note>\s+small share)?$"
)


def rows_of(lines: list[str]) -> list[re.Match[str]]:
    return [m for line in lines if (m := ROW.match(line))]


@pytest.fixture
def three(tmp_path: Path) -> list[Path]:
    fn_a, fn_b = collide_in(range(14, 19))
    return [
        factors_lora(tmp_path, "a.safetensors", fn_a),
        factors_lora(tmp_path, "b.safetensors", fn_b),
        factors_lora(tmp_path, "c.safetensors", random_fn(3)),
    ]


def argv_for(paths: list[Path]) -> list[str]:
    return [x for p in paths for x in ("--lora", str(p))]


def test_the_bar_is_signed_and_scaled_to_twenty_characters_for_a_cosine_of_one() -> None:
    assert bar_of(1.0) == "+" * 20
    assert bar_of(-1.0) == "-" * 20
    assert bar_of(0.5) == "+" * 10
    assert bar_of(-0.26) == "-" * 5
    assert bar_of(0.02) == ""
    assert bar_of(None) == ""
    assert bar_of(1.7) == "+" * 20  # never longer than the column


def test_the_map_of_the_worst_pair_has_one_row_per_block(
    three: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    report = run_paths(*three)
    _, out, _ = run_compat(capsys, *argv_for(three))
    titles = [line for line in out.splitlines() if line.startswith("Blocks of")]
    assert titles == ["Blocks of the worst pair (1 + 2):"]
    rows = rows_of(section(out, "Blocks of"))
    assert [int(m["block"]) for m in rows] == list(range(28))
    pair = report.pairs[0]
    for match, row in zip(rows, pair.blocks, strict=True):
        assert row.measures.cosine is not None
        assert match["a"] == f"{row.share_a * 100:.1f}"
        assert match["b"] == f"{row.share_b * 100:.1f}"
        assert match["cos"] == f"{row.measures.cosine:+.3f}"
        assert len(match["bar"]) == round(abs(row.measures.cosine) * 20)
        assert set(match["bar"]) <= {"+" if row.measures.cosine > 0 else "-"}
        assert match["overlap"] == f"{row.measures.overlap_adjusted:.2f}"
        assert match["strength"] == f"{row.measures.strength_ratio:.2f}"


def test_the_light_letter_of_a_block_is_the_worst_of_its_three_lights(
    three: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = run_compat(capsys, *argv_for(three))
    letters = {int(m["block"]): m["light"] for m in rows_of(section(out, "Blocks of"))}
    assert {letters[b] for b in range(14, 19)} == {"R"}
    assert {letters[b] for b in (0, 5, 27)} == {"G"}


def test_a_block_where_a_lora_has_a_small_share_is_marked_and_not_judged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    quiet = random_fn(2)

    def fn_b(module: LoraModule) -> Factors:
        down, up = quiet(module)
        return (down * 0.01, up) if block_of(module) < 5 else (down, up)

    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    report = run_paths(a, b)
    _, out, _ = run_compat(capsys, *argv_for([a, b]))
    rows = rows_of(section(out, "Blocks of"))
    for match, row in zip(rows, report.pairs[0].blocks, strict=True):
        assert (match["light"] == ".") == (not row.significant)
        assert (match["note"] is not None) == (not row.significant)
    assert any(m["note"] for m in rows) and any(not m["note"] for m in rows)
    legend = " ".join(section(out, "Blocks of"))
    assert "small share" in legend and "not judged" in legend


def test_all_pairs_prints_the_map_of_every_pair(
    three: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, _ = run_compat(capsys, *argv_for(three), "--all-pairs")
    titles = [line for line in out.splitlines() if line.startswith("Blocks of")]
    assert titles == [
        "Blocks of pair 1 + 2:",
        "Blocks of pair 1 + 3:",
        "Blocks of pair 2 + 3:",
    ]
    for title in titles:
        assert len(rows_of(section(out, title))) == 28


def test_two_loras_have_one_map_named_after_the_pair(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    _, out, _ = run_compat(capsys, *argv_for([a, b]))
    assert [line for line in out.splitlines() if line.startswith("Blocks of")] == [
        "Blocks of pair 1 + 2:"
    ]


def test_a_larger_generation_has_a_row_for_each_of_its_blocks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1), blocks=40)
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2))
    _, out, _ = run_compat(capsys, *argv_for([a, b]))
    assert len(rows_of(section(out, "Blocks of"))) == 40


def _with(
    pair: PairResult,
    light: Light,
    *,
    cosine: float | None = None,
    overlap: float | None = None,
    strength: float | None = None,
) -> PairResult:
    total = replace(pair.total, cosine=cosine, overlap_adjusted=overlap, strength_ratio=strength)
    return replace(pair, light=light, total=total)


def test_the_worst_pair_is_the_one_with_the_worst_light_then_the_largest_severity(
    three: list[Path],
) -> None:
    report = run_paths(*three)
    first, second, third = report.pairs
    # a larger severity wins between equal lights: here the cosine decides
    yellow = replace(
        report,
        pairs=(
            _with(first, Light.YELLOW, cosine=0.3),
            _with(second, Light.YELLOW, cosine=-0.45),
            _with(third, Light.GREEN, cosine=0.9),
        ),
    )
    assert worst_pair(yellow) is yellow.pairs[1]
    # a worse light wins whatever the numbers
    red = replace(yellow, pairs=(*yellow.pairs[:2], _with(third, Light.RED)))
    assert worst_pair(red) is red.pairs[2]
    nothing = replace(report, pairs=tuple(_with(p, Light.GREEN) for p in report.pairs))
    assert worst_pair(nothing) is nothing.pairs[0]


def test_a_pair_red_by_strength_with_a_low_cosine_beats_a_pair_red_by_a_smaller_cosine(
    three: list[Path],
) -> None:
    report = run_paths(*three)
    first, second, third = report.pairs
    by_strength = _with(first, Light.RED, cosine=0.05, strength=4.0)  # 4.0 / 2.5 = 1.6
    by_cosine = _with(second, Light.RED, cosine=0.55, strength=1.4)  # 0.55 / 0.5 = 1.1
    mixed = replace(report, pairs=(by_cosine, by_strength, _with(third, Light.GREEN)))
    assert worst_pair(mixed) is mixed.pairs[1]
    # and a pair yellow by cosine alone does not beat either of them
    calm = replace(mixed, pairs=(_with(first, Light.YELLOW, cosine=0.45), by_strength, by_cosine))
    assert worst_pair(calm) is calm.pairs[1]


def test_the_overlap_above_chance_counts_in_the_severity(three: list[Path]) -> None:
    report = run_paths(*three)
    first, second, third = report.pairs
    overlap = replace(
        report,
        pairs=(
            _with(first, Light.RED, cosine=0.6),  # 1.2
            _with(second, Light.RED, overlap=0.9, cosine=0.1),  # 1.5
            _with(third, Light.RED, cosine=-0.7),  # 1.4
        ),
    )
    assert worst_pair(overlap) is overlap.pairs[1]


def test_a_judged_block_without_any_light_is_labelled_not_measured(three: list[Path]) -> None:
    report = run_paths(*three)
    first = report.pairs[0]
    bare = replace(
        first.blocks[3],
        significant=True,
        cosine_light=None,
        overlap_light=None,
        strength_light=None,
    )
    changed = replace(
        report,
        pairs=(
            replace(first, blocks=(*first.blocks[:3], bare, *first.blocks[4:])),
            *report.pairs[1:],
        ),
    )
    lines = block_map_lines(changed, all_pairs=True)
    row = next(line for line in lines if re.match(r"\s+3\s", line))
    assert row.endswith("  ?  not measured")
    assert not row.rstrip().endswith(".")
    assert any("'?' means" in line for line in lines)
    other = next(line for line in lines if re.match(r"\s+4\s", line))
    assert "not measured" not in other
