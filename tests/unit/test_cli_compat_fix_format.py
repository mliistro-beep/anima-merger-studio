"""The text of `compat-fix`: the branches of what was understood, the counts and the table."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger.cli_compat_fix_format import (
    check_summary,
    report_lines,
    result_lines,
    understood_lines,
)
from anima_merger.cli_compat_fix_table import table_lines
from anima_merger.core.compat_fix import check_compat_fix, run_compat_fix
from anima_merger.core.compat_fix_types import FixCounts, LoraFixReport
from anima_merger.core.compat_types import ModuleProblem
from anima_merger.core.lora_merge_prepare import prepare_merge
from anima_merger.core.precision import Precision
from tests.unit.compat_fix_helpers import first_blocks, fix_request, two_loras


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    return two_loras(tmp_path, only=first_blocks(2))


def understood(pair: tuple[Path, Path], **options: Any) -> list[str]:
    request = fix_request(*pair, **options)
    return understood_lines(
        request, prepare_merge(request.merge_request()), Path("/o/x.safetensors")
    )


def report_of(pair: tuple[Path, Path], **options: Any) -> LoraFixReport:
    return check_compat_fix(fix_request(*pair, **options)).report


@pytest.mark.parametrize(
    ("amount", "words"),
    [(1.0, "1 (all of the common part)"), (0.0, "0 (nothing is removed)"),
     (0.33, "0.33 (a share of the common part)")],
)  # fmt: skip
def test_the_amount_is_said_in_words(pair: tuple[Path, Path], amount: float, words: str) -> None:
    assert f"  Amount: {words}" in understood(pair, amount=amount)


def test_the_options_are_echoed_in_the_form_the_user_can_type_back(
    pair: tuple[Path, Path],
) -> None:
    lines = understood(
        pair, side="input", directions=3, blocks={4, 1}, precision=Precision.FP16,
        hash_sources=False, fix_source_blocks=28,
    )  # fmt: skip
    assert "  Side: input (only the down matrices change)" in lines
    assert "  Directions: 3" in lines
    assert "  Blocks: 1, 4 (the other blocks are copied as they are)" in lines
    assert "  Precision: fp16" in lines
    assert "  Hash of the sources: no (--no-hash)" in lines
    assert any("(as you said)" in x and "--fix-source-blocks" not in x for x in lines)
    assert any("a guess from its blocks; give --keep-source-blocks" in x for x in lines)


def test_the_counts_list_only_the_reasons_that_happened() -> None:
    from anima_merger.cli_compat_fix_format import _count_lines

    counts = FixCounts(
        corrected=5, copied_only_fixed=1, copied_text_encoder=2, copied_outside_blocks=3,
        copied_no_update=4, copied_amount_zero=6, left_out_problem=7,
    )  # fmt: skip
    lines = _count_lines(counts, "output")
    assert lines[0] == "Modules of the LoRA to fix: 28 in all"
    assert "  corrected (the up matrix was changed): 5" in lines
    for text in (
        "  copied, not in the reference: 1", "  copied, text encoder: 2",
        "  copied, outside the blocks chosen: 3",
        "  copied, no update in one of the two LoRAs: 4", "  copied, the amount is 0: 6",
        "  left out because of a problem (copied as they are): 7",
    ):  # fmt: skip
        assert text in lines
    only = _count_lines(FixCounts(2, 0, 0, 0, 0, 0, 0), "input")
    assert only == [
        "Modules of the LoRA to fix: 2 in all",
        "  corrected (the down matrix was changed): 2",
    ]


def test_the_problems_are_listed_after_the_findings(pair: tuple[Path, Path]) -> None:
    report = replace(
        report_of(pair), problems=(ModuleProblem(1, "fix.safetensors", "blocks.0.mlp", "bad"),)
    )
    lines = report_lines(report)
    at = next(i for i, x in enumerate(lines) if x.startswith("Modules that could not be measured"))
    assert any(x.startswith("Findings") for x in lines[:at])
    assert "  - fix.safetensors: blocks.0.mlp: bad" in lines


def test_the_report_has_no_empty_section_and_ends_with_the_reliability_note(
    pair: tuple[Path, Path],
) -> None:
    lines = report_lines(report_of(pair))
    assert lines[-1].startswith("Reliability: ") and lines[-1].endswith(".")
    assert not any(a == "" and b == "" for a, b in zip(lines, lines[1:], strict=False))
    assert lines[0].startswith("Result of the fix (the measures are certo")


def test_the_table_skips_the_blocks_and_components_with_nothing_to_show(
    pair: tuple[Path, Path],
) -> None:
    lines = table_lines(report_of(pair))
    rows = [x.split()[0:2] for x in lines if x.startswith("  block")]
    assert rows == [["block", "0"], ["block", "1"]]
    assert any(x.startswith("  self_attn") for x in lines)


def test_a_share_that_is_not_defined_is_n_a(pair: tuple[Path, Path]) -> None:
    report = report_of(pair)
    empty = replace(report.total, energy_before=0.0, energy_after=0.0)
    lines = table_lines(replace(report, total=empty))
    assert next(x for x in lines if x.startswith("  total ")).rstrip().endswith("n/a")


@pytest.mark.parametrize(
    ("count", "written", "text"),
    [
        (1, False, "Check passed: 1 warning. No LoRA was created."),
        (0, False, "Check passed: 0 warnings. No LoRA was created."),
        (3, True, "Check passed: 3 warnings. No LoRA was created (the JSON was written)."),
    ],
)
def test_the_check_summary(count: int, written: bool, text: str) -> None:
    assert check_summary(count, json_written=written) == text


def test_the_result_names_the_file_the_recipe_and_the_next_command(
    tmp_path: Path, pair: tuple[Path, Path]
) -> None:
    dest = tmp_path / "my fixed.safetensors"
    result = run_compat_fix(fix_request(*pair), dest, protected=[])
    lines = result_lines(result, None, pair[0])
    assert any(x == f"Written: {dest} (-)" for x in lines)
    assert any(f"--lora '{dest}'" in x for x in lines)
    assert lines[-1].endswith("da verificare su Anima.")


@pytest.mark.parametrize("value", [-1e-9, -0.0, 4e-4, -4e-4])
def test_a_cosine_that_rounds_to_zero_prints_as_plus_zero(
    pair: tuple[Path, Path], value: float
) -> None:
    report = report_of(pair)
    before = replace(report.total.before, cosine=value)
    after = replace(report.total.after, cosine=value)
    cell = replace(report.total, before=before, after=after)
    row = next(x for x in table_lines(replace(report, total=cell)) if x.startswith("  total "))
    assert "-0.000" not in row and "+0.000 -> +0.000" in row


def test_a_small_negative_cosine_that_does_not_round_to_zero_keeps_its_sign(
    pair: tuple[Path, Path],
) -> None:
    report = report_of(pair)
    before = replace(report.total.before, cosine=-0.0006)
    row = next(
        x
        for x in table_lines(replace(report, total=replace(report.total, before=before)))
        if x.startswith("  total ")
    )
    assert "-0.001 ->" in row


def test_the_next_command_is_read_back_by_the_real_compat_parser() -> None:
    import shlex

    from anima_merger import cli
    from anima_merger.cli_compat_fix_format import next_step_lines

    lines = next_step_lines(Path("my ref.safetensors"), Path("/o/new's.safetensors"))
    command = next(x for x in lines if x.startswith("  anima-merger compat "))
    argv = shlex.split(command)
    args = cli._parse(argv[1:])
    assert [g.path for g in args.lora_groups] == [
        Path("my ref.safetensors"),
        Path("/o/new's.safetensors"),
    ]


def test_a_relative_reference_that_starts_with_a_dash_is_written_with_a_dot_slash() -> None:
    import shlex

    from anima_merger import cli
    from anima_merger.cli_compat_fix_format import next_step_lines

    lines = next_step_lines(Path("-ref.safetensors"), Path("/o/new.safetensors"))
    command = next(x for x in lines if x.startswith("  anima-merger compat "))
    assert "--lora ./-ref.safetensors --lora /o/new.safetensors" in command
    args = cli._parse(shlex.split(command)[1:])
    assert args.lora_groups[0].path == Path("-ref.safetensors")


@pytest.mark.parametrize("which", ["reference", "written"])
def test_unusual_characters_in_a_path_give_a_note_instead_of_a_ready_command(which: str) -> None:
    from anima_merger.cli_compat_fix_format import next_step_lines

    odd = Path("/o/bad\x1b[31m‮.safetensors")
    fine = Path("/o/fine.safetensors")
    lines = next_step_lines(*((odd, fine) if which == "reference" else (fine, odd)))
    text = "\n".join(lines)
    assert "\x1b" not in text and "‮" not in text
    assert "anima-merger compat --lora" not in text
    assert "the file name has unusual characters, so the command is not shown ready" in text
    assert "da verificare su Anima" in lines[-1]
