"""The suggestions of `compat`: ready-to-use fragments that the real parsers read back."""

import re
from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli_compat_advice import problem_lines, suggestion_lines
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.compat_types import ModuleProblem
from anima_merger.core.weights_text import parse_weights
from tests.unit.compat_cli_helpers import (
    collide_in,
    lora_pair_same,
    lora_pair_unrelated,
    run_compat,
    section,
    tagged_metadata,
)
from tests.unit.compat_helpers import factors_lora, pattern_fn, random_fn, run_paths
from tests.unit.conversion_helpers import poke_f32

STRENGTH = re.compile(r"--strength (-?\d+(?:\.\d+)?)")
WEIGHTS = re.compile(r'--weights "([^"]*)"')
PROFILE = build_profile(GENERATIONS[28])


def argv_for(paths: list[Path]) -> list[str]:
    return [x for p in paths for x in ("--lora", str(p))]


def numbered(lines: list[str]) -> list[str]:
    return [line for line in lines if re.match(r"  \d+\. ", line)]


def test_a_pair_that_adds_up_twice_gets_a_ready_strength_for_the_lora_to_lower(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_same(tmp_path)
    report = run_paths(a, b)
    (suggestion,) = [s for s in report.suggestions if s.kind == "lower_strength"]
    _, out, _ = run_compat(capsys, *argv_for([a, b]))
    lines = section(out, "Suggestions")
    (item,) = [line for line in numbered(lines) if "lower" in line]
    assert item.startswith("  1. [probabile] ")
    assert suggestion.text in item
    at = next(i for i, line in enumerate(lines) if line.startswith("     ready to use: "))
    fragment = lines[at]
    assert fragment == f"     ready to use: --strength {suggestion.strength:g}"
    assert lines[at - 1] == (
        f"     for LoRA {suggestion.lora + 1} (two.safetensors), after its --lora:"
    )
    printed = float(STRENGTH.search(fragment).group(1))  # type: ignore[union-attr]
    assert printed == suggestion.strength and printed < 0.5


def test_the_printed_strength_is_read_back_by_the_parser_and_fixes_the_pair(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_same(tmp_path)
    _, out, _ = run_compat(capsys, *argv_for([a, b]))
    value = STRENGTH.search("\n".join(section(out, "Suggestions"))).group(1)  # type: ignore[union-attr]
    args = cli._parse(["compat", "--lora", str(a), "--lora", str(b), "--strength", value])
    assert args.lora_groups[1].strength == float(value)
    _, again, _ = run_compat(capsys, "--lora", a, "--lora", b, "--strength", value)
    row = next(line for line in section(again, "Pairs:") if line.lstrip().startswith("1 + 2"))
    assert float(row.split()[-2]) < 1.5
    assert "lower" not in "\n".join(numbered(section(again, "Suggestions")))


def test_a_collision_in_some_blocks_gets_ready_block_weights_that_parse_and_fix_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fn_a, fn_b = collide_in(range(14, 19))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    report = run_paths(a, b)
    (limit,) = [s for s in report.suggestions if s.kind == "limit_blocks"]
    _, out, _ = run_compat(capsys, *argv_for([a, b]))
    lines = section(out, "Suggestions")
    item = next(line for line in numbered(lines) if "block weights" in line)
    assert "[da verificare su Anima]" in item
    at = next(i for i, line in enumerate(lines) if "ready to use: --weights" in line)
    fragment = lines[at]
    assert lines[at - 1] == "     for LoRA 2 (b.safetensors), after its --lora:"
    assert fragment.startswith('     ready to use: --weights "') and fragment.endswith('"')
    text = WEIGHTS.search(fragment).group(1)  # type: ignore[union-attr]
    assert text == limit.weights_text
    weights = parse_weights(PROFILE, text)
    assert weights.weight_for("blocks.16.self_attn.q_proj.weight") == 0.0
    assert weights.weight_for("blocks.13.self_attn.q_proj.weight") == 1.0
    args = cli._parse(["compat", "--lora", str(a), "--lora", str(b), "--weights", text])
    assert args.lora_groups[1].weights == text
    _, again, _ = run_compat(capsys, "--lora", a, "--lora", b, "--weights", text)
    assert section(again, "Overall light:")[0].startswith("Overall light: green")


def test_the_same_trigger_word_gets_a_suggestion_without_a_ready_fragment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    meta = tagged_metadata("mychar")
    a = factors_lora(tmp_path, "mychar_a.safetensors", random_fn(1), metadata=meta)
    b = factors_lora(tmp_path, "mychar_b.safetensors", random_fn(1), metadata=meta)
    _, out, _ = run_compat(capsys, *argv_for([a, b]))
    lines = section(out, "Suggestions")
    item = next(line for line in numbered(lines) if "trigger word" in line)
    assert "[da verificare su Anima]" in item
    following = lines[lines.index(item) + 1 :]
    assert not following or numbered(following[:1]) or "ready to use" not in following[0]


def test_when_lowering_one_lora_is_not_enough_no_fragment_is_invented(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [factors_lora(tmp_path, f"{n}.safetensors", pattern_fn([0, 1], [0, 1])) for n in "abc"]
    report = run_paths(*paths)
    together = [s for s in report.suggestions if s.other == -1]
    assert together and together[0].strength is None
    _, out, _ = run_compat(capsys, *argv_for(paths))
    lines = section(out, "Suggestions")
    assert any("lowering this LoRA alone is not enough" in line for line in lines)
    assert sum("ready to use" in line for line in lines) == sum(
        1
        for s in report.suggestions
        if s.strength is not None or s.weights_text is not None or s.kind == "fix_conflict"
    )


def test_a_green_pair_says_that_nothing_needs_fixing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    _, out, _ = run_compat(capsys, *argv_for([a, b]))
    assert section(out, "Suggestions")[0] == "Suggestions: none (the measures give nothing to fix)"


def test_the_findings_are_listed_with_their_reliability_label(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = factors_lora(
        tmp_path, "mychar_a.safetensors", random_fn(1), metadata=tagged_metadata("mychar")
    )
    b = factors_lora(
        tmp_path, "mychar_b.safetensors", random_fn(2), metadata=tagged_metadata("mychar")
    )
    report = run_paths(a, b, a)
    _, out, _ = run_compat(capsys, *argv_for([a, b, a]))
    lines = section(out, "Findings")
    assert lines[0] == f"Findings ({len(report.findings)}):"
    items = [line for line in lines if line.startswith("  - ")]
    assert len(items) == len(report.findings) >= 2
    assert any(
        "same trigger word 'mychar'" in line and "(reliability: probabile)" in line
        for line in items
    )
    assert any("was given 2 times" in line and "(reliability: certo)" in line for line in items)
    assert all(line.startswith("  - warning: ") for line in items)


def test_a_check_without_findings_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    _, out, _ = run_compat(capsys, *argv_for([a, b]))
    assert section(out, "Findings")[0] == "Findings: none"


def test_a_module_that_could_not_be_measured_is_listed_with_its_lora(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    poke_f32(a, "lora_unet_blocks_2_mlp_layer1.lora_down.weight", 0, float("nan"))
    _, out, _ = run_compat(capsys, *argv_for([a, b]))
    lines = section(out, "Modules that could not be measured (1):")
    assert len(lines) == 2
    assert lines[1].startswith("  - one.safetensors: blocks.2.mlp.layer1: ")
    assert "left out of the sums" in " ".join(lines)
    assert "Modules that could not be measured" not in "\n".join(
        run_compat_text_without_problems(tmp_path, capsys)
    )


def run_compat_text_without_problems(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> list[str]:
    a = factors_lora(tmp_path, "x.safetensors", random_fn(5))
    b = factors_lora(tmp_path, "y.safetensors", random_fn(6))
    return run_compat(capsys, *argv_for([a, b]))[1].splitlines()


def test_the_report_ends_with_the_reminder_about_what_is_certain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    _, out, _ = run_compat(capsys, *argv_for([a, b]))
    last = section(out, "Reminder")
    assert out.rstrip().splitlines()[-len(last) :] == last
    text = " ".join(last)
    assert "measures are certo" in text
    assert "da verificare su Anima" in text
    assert "does not mean" in text and "0.08" in text
    assert "test image" in text


def test_only_the_first_problems_are_listed_and_the_base_is_named_as_such(
    tmp_path: Path,
) -> None:
    a, b = lora_pair_unrelated(tmp_path)
    report = run_paths(a, b)
    proto = ModuleProblem(0, "one.safetensors", "blocks.1.mlp.layer1", "has NaN")
    many = replace(
        report,
        problems=(
            ModuleProblem(-1, "base.safetensors", "blocks.0.mlp.layer1", "unreadable"),
            *(replace(proto, module=f"blocks.{n}.mlp.layer1") for n in range(11)),
        ),
    )
    lines = problem_lines(many)
    assert lines[0].startswith("Modules that could not be measured (12):")
    assert lines[1] == "  - base checkpoint base.safetensors: blocks.0.mlp.layer1: unreadable"
    assert len(lines) == 1 + 10 + 1
    assert lines[-1] == "  ... and 2 more (see --json)"
    assert problem_lines(report) == []


def test_weights_for_another_generation_than_the_lora_say_how_many_blocks(
    tmp_path: Path,
) -> None:
    fn_a, fn_b = collide_in(range(14, 19))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    report = run_paths(a, b)
    (limit,) = [s for s in report.suggestions if s.kind == "limit_blocks"]
    moved = replace(
        report,
        target_blocks=40,
        loras=(report.loras[0], replace(report.loras[1], made_for_blocks=28, remapped=True)),
    )
    lines = suggestion_lines(moved)
    at = next(i for i, line in enumerate(lines) if "--weights" in line)
    assert (
        lines[at - 1]
        == "     for LoRA 2 (b.safetensors), after its --lora (written for 40 blocks):"
    )
    same = suggestion_lines(report)
    at = next(i for i, line in enumerate(same) if "--weights" in line)
    assert "written for" not in same[at - 1]
    # a strength does not depend on the generation: no remark
    lower = [s for s in moved.suggestions if s.strength is not None]
    assert limit.weights_text and not any(
        "written for" in line for line in suggestion_lines(replace(moved, suggestions=tuple(lower)))
    )


SAFE_WEIGHTS = re.compile(r"^[\w.,= \-+]*$")


def test_every_printed_weights_text_is_safe_inside_double_quotes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fn_a, fn_b = collide_in(range(2, 5))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    seen = 0
    for own in ("global=1", "global=0.5, blocks.0-3=0.25", "blocks.10-12=0.8"):
        _, out, _ = run_compat(capsys, "--lora", a, "--lora", b, "--weights", own)
        for text in WEIGHTS.findall(out):
            assert SAFE_WEIGHTS.match(text), text
            seen += 1
    assert seen >= 3
